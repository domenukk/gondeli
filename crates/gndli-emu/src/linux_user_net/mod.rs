// SPDX-License-Identifier: MIT OR Apache-2.0
//! Portable Linux socket, poll, select, and epoll syscalls for [`LinuxUserEnv`].
//!
//! Supports three explicit modes via [`crate::LinuxNetMode`]:
//! - `Disabled` (default, fail-closed): all `socket`/`socketpair` calls return `EACCES` (`-13`)
//!   unless `allow_local_socketpair` is explicitly opted in outside secure mode.
//! - `Mock`: 100% pure-Rust in-memory TCP/UDP/Unix loopback engine with [`crate::SyscallHook::on_mock_net`]
//!   interception (works identically on macOS, Linux, Windows, WASM, and under `--secure`).
//! - `Host`: portable `std::net` + `#[cfg(unix)] std::os::unix::net` backend (denied under
//!   `HostFsPolicy::DeniedBySandbox` and on `wasm32`).

#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod host;
pub(crate) mod mock;
pub(crate) mod poll;
pub(crate) mod sockaddr;

use std::collections::BTreeMap;

use gndli_core::{Address, AddressSpaceId, Endianness};
use gndli_sleigh::IsaInfo;

use crate::error::EmuExit;
use crate::linux_user::{LinuxUserEnv, SysOp};
use crate::linux_user_config::LinuxNetMode;
use crate::linux_user_hooks::{
    DEFAULT_MAX_MOCK_NET_EVENTS, MockNetAction, MockNetEvent, MockSockAddr,
};
use crate::mem::SoftMmu;
use crate::state::CpuState;

#[cfg(not(target_arch = "wasm32"))]
use host::HostNetEngine;
use mock::MockNetEngine;
use poll::EpollInstance;
use sockaddr::{read_guest_sockaddr, write_guest_sockaddr};

// Portable asm-generic Linux socket & errno constants.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const EIO: i64 = -5;
pub(crate) const EBADF: i64 = -9;
pub(crate) const EAGAIN: i64 = -11;
pub(crate) const EACCES: i64 = -13;
pub(crate) const EFAULT: i64 = -14;
pub(crate) const EINVAL: i64 = -22;
pub(crate) const EMFILE: i64 = -24;
pub(crate) const EPIPE: i64 = -32;
pub(crate) const ENOTSOCK: i64 = -88;
pub(crate) const EDESTADDRREQ: i64 = -89;
pub(crate) const EMSGSIZE: i64 = -90;
pub(crate) const ENOPROTOOPT: i64 = -92;
pub(crate) const EOPNOTSUPP: i64 = -95;
pub(crate) const EAFNOSUPPORT: i64 = -97;
pub(crate) const EADDRINUSE: i64 = -98;
pub(crate) const EADDRNOTAVAIL: i64 = -99;
pub(crate) const ECONNRESET: i64 = -104;
pub(crate) const EISCONN: i64 = -106;
pub(crate) const ENOTCONN: i64 = -107;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const ETIMEDOUT: i64 = -110;
pub(crate) const ECONNREFUSED: i64 = -111;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const EHOSTUNREACH: i64 = -113;

pub(crate) const AF_UNIX: u32 = 1;
pub(crate) const AF_INET: u32 = 2;
pub(crate) const AF_INET6: u32 = 10;

pub(crate) const SOCK_STREAM: u32 = 1;
pub(crate) const SOCK_DGRAM: u32 = 2;
pub(crate) const SOCK_TYPE_MASK: u64 = 0xf;
pub(crate) const SOCK_NONBLOCK: u64 = 0x800;
pub(crate) const SOCK_CLOEXEC: u64 = 0x8_0000;

pub(crate) const SOL_SOCKET: i32 = 1;
pub(crate) const IPPROTO_TCP: i32 = 6;
pub(crate) const SO_REUSEADDR: i32 = 2;
pub(crate) const SO_TYPE: i32 = 3;
pub(crate) const SO_ERROR: i32 = 4;
pub(crate) const SO_SNDBUF: i32 = 7;
pub(crate) const SO_RCVBUF: i32 = 8;
pub(crate) const SO_KEEPALIVE: i32 = 9;
pub(crate) const TCP_NODELAY: i32 = 1;

pub(crate) const MSG_PEEK: u64 = 0x02;
pub(crate) const MSG_DONTWAIT: u64 = 0x40;

pub(crate) const SHUT_RD: i32 = 0;
pub(crate) const SHUT_WR: i32 = 1;
pub(crate) const SHUT_RDWR: i32 = 2;

pub(crate) const POLLIN: u32 = 0x0001;
pub(crate) const POLLOUT: u32 = 0x0004;
pub(crate) const POLLERR: u32 = 0x0008;
pub(crate) const POLLHUP: u32 = 0x0010;
pub(crate) const POLLNVAL: u32 = 0x0020;
pub(crate) const POLLRDHUP: u32 = 0x2000;

pub(crate) const SOCKADDR_IN_LEN: usize = 16;
pub(crate) const SOCKADDR_IN6_LEN: usize = 28;
pub(crate) const SOCKADDR_UN_HEADER: usize = 2;
pub(crate) const SOCKADDR_UN_MAX_PATH: usize = 108;
pub(crate) const MAX_NET_IO_CHUNK: usize = 16 * 1024 * 1024;
pub(crate) const MAX_MSGHDR_IOV: usize = 1_024;
/// Maximum payload bytes retained per recorded `MockNetEvent::Send` (full slice still goes to hooks).
const MAX_RECORDED_EVENT_PAYLOAD: usize = 4 * 1024;
/// Maximum cumulative payload bytes retained in `NetState::mock_events` (`1 MiB`).
const MAX_RECORDED_EVENTS_TOTAL_BYTES: usize = 1024 * 1024;

/// Per-environment network and epoll state.
#[derive(Clone, Debug, Default)]
pub(crate) struct NetState {
    pub mode: LinuxNetMode,
    pub allow_disabled_unix_socketpair: bool,
    pub mock: MockNetEngine,
    #[cfg(not(target_arch = "wasm32"))]
    pub host: HostNetEngine,
    pub epolls: BTreeMap<i32, EpollInstance>,
    pub mock_events: Vec<MockNetEvent>,
    pub max_mock_events: usize,
    pub mock_events_bytes: usize,
}

impl NetState {
    pub fn new() -> Self {
        Self {
            mode: LinuxNetMode::Disabled,
            allow_disabled_unix_socketpair: false,
            mock: MockNetEngine::default(),
            #[cfg(not(target_arch = "wasm32"))]
            host: HostNetEngine::default(),
            epolls: BTreeMap::new(),
            mock_events: Vec::new(),
            max_mock_events: DEFAULT_MAX_MOCK_NET_EVENTS,
            mock_events_bytes: 0,
        }
    }

    pub fn is_socket_fd(&self, fd: i32) -> bool {
        if self.mock.contains_fd(fd) {
            return true;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if self.host.contains_fd(fd) {
            return true;
        }
        false
    }

    pub fn open_socket_and_epoll_count(&self) -> usize {
        let base = self.mock.sockets.len() + self.epolls.len();
        #[cfg(not(target_arch = "wasm32"))]
        {
            base + self.host.open_count()
        }
        #[cfg(target_arch = "wasm32")]
        {
            base
        }
    }

    pub fn close_fd(&mut self, fd: i32) -> bool {
        let mut closed = self.epolls.remove(&fd).is_some();
        for inst in self.epolls.values_mut() {
            let _rem = inst.entries.remove(&fd);
        }
        if self.mock.close(fd) {
            self.record_mock_event(MockNetEvent::Close { fd });
            closed = true;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if self.host.close(fd) {
            closed = true;
        }
        closed
    }

    pub fn dup_fd(&mut self, old_fd: i32, new_fd: i32) -> bool {
        if let Some(inst) = self.epolls.get(&old_fd).cloned() {
            let _prev = self.epolls.insert(new_fd, inst);
            return true;
        }
        if self.mock.dup_fd(old_fd, new_fd) {
            return true;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if self.host.dup_fd(old_fd, new_fd) {
            return true;
        }
        false
    }

    pub fn record_mock_event(&mut self, event: MockNetEvent) {
        if self.mock_events.len() >= self.max_mock_events {
            return;
        }
        let bounded = match event {
            MockNetEvent::Send { fd, peer, mut data } => {
                let rem = MAX_RECORDED_EVENTS_TOTAL_BYTES.saturating_sub(self.mock_events_bytes);
                let cap = MAX_RECORDED_EVENT_PAYLOAD.min(rem);
                data.truncate(cap);
                self.mock_events_bytes = self.mock_events_bytes.saturating_add(data.len());
                MockNetEvent::Send { fd, peer, data }
            }
            other => other,
        };
        self.mock_events.push(bounded);
    }
}

/// Outcome of dispatching a network or poll syscall (may yield cooperatively).
pub(crate) enum NetStep {
    /// Syscall completed synchronously with return value `ret`.
    Return(i64),
    /// Cooperative scheduler switched to another thread/process (do not write return yet).
    Switched,
}

impl LinuxUserEnv {
    fn invoke_mock_hook(&mut self, event: MockNetEvent) -> Result<MockNetAction, EmuExit> {
        let decision = self.syscall_hook.on_mock_net(&event);
        self.net.record_mock_event(event);
        if let MockNetAction::Abort(msg) = decision {
            return Err(EmuExit::HostTrap(msg));
        }
        Ok(decision)
    }

    /// Dispatch network and poll/select/epoll syscalls. Returns `None` when `op` is unrelated.
    pub(crate) fn handle_net_syscall(
        &mut self,
        op: SysOp,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        addr: Address,
        args: &[u64; 6],
    ) -> Result<Option<NetStep>, EmuExit> {
        let space = isa.default_space;
        let endian = isa.endian;
        let ptr_sz = if isa.addr_bits <= 32 { 4 } else { 8 };
        let step = match op {
            SysOp::Socket => self.sys_socket(args[0], args[1], args[2])?,
            SysOp::Socketpair => self.sys_socketpair(mmu, isa, args)?,
            SysOp::Bind => self.sys_bind(mmu, space, endian, args[0] as i32, args[1], args[2])?,
            SysOp::Listen => self.sys_listen(args[0] as i32, args[1] as i32)?,
            SysOp::Accept => self.sys_accept(cpu, mmu, isa, insn_addr_args(addr, args, false))?,
            SysOp::Accept4 => self.sys_accept(cpu, mmu, isa, insn_addr_args(addr, args, true))?,
            SysOp::Connect => {
                self.sys_connect(mmu, space, endian, args[0] as i32, args[1], args[2])?
            }
            SysOp::Sendto => self.sys_sendto(mmu, space, endian, args)?,
            SysOp::Recvfrom => self.sys_recvfrom(cpu, mmu, isa, addr, args)?,
            SysOp::Sendmsg => self.sys_sendmsg(mmu, space, ptr_sz, endian, args)?,
            SysOp::Recvmsg => self.sys_recvmsg(cpu, mmu, isa, addr, args)?,
            SysOp::Shutdown => self.sys_shutdown(args[0] as i32, args[1] as i32)?,
            SysOp::Setsockopt => self.sys_setsockopt(mmu, space, endian, args),
            SysOp::Getsockopt => self.sys_getsockopt(mmu, space, endian, args),
            SysOp::Getsockname => self.sys_get_sock_or_peer_name(mmu, isa, args, false),
            SysOp::Getpeername => self.sys_get_sock_or_peer_name(mmu, isa, args, true),
            SysOp::Poll | SysOp::Ppoll => {
                self.sys_poll(cpu, mmu, isa, addr, args, matches!(op, SysOp::Ppoll))?
            }
            SysOp::Select | SysOp::Pselect6 => self.sys_select(cpu, mmu, isa, addr, args)?,
            SysOp::EpollCreate1 => NetStep::Return(self.sys_epoll_create1(args[0])),
            SysOp::EpollCtl => NetStep::Return(self.sys_epoll_ctl(mmu, isa, args)),
            SysOp::EpollWait | SysOp::EpollPwait => {
                self.sys_epoll_wait(cpu, mmu, isa, addr, args)?
            }
            _ => return Ok(None),
        };
        Ok(Some(step))
    }

    fn sys_socket(
        &mut self,
        domain_raw: u64,
        type_raw: u64,
        proto_raw: u64,
    ) -> Result<NetStep, EmuExit> {
        if self.net.mode == LinuxNetMode::Disabled
            || (self.net.mode == LinuxNetMode::Host
                && (self.secure
                    || self.sandbox_policy
                        == crate::linux_user_config::HostFsPolicy::DeniedBySandbox))
        {
            return Ok(NetStep::Return(EACCES));
        }
        let domain = domain_raw as u32;
        let sock_type = (type_raw & SOCK_TYPE_MASK) as u32;
        let nonblock = (type_raw & SOCK_NONBLOCK) != 0;
        let cloexec = (type_raw & SOCK_CLOEXEC) != 0;
        if !matches!(domain, AF_UNIX | AF_INET | AF_INET6) {
            return Ok(NetStep::Return(EAFNOSUPPORT));
        }
        if !matches!(sock_type, SOCK_STREAM | SOCK_DGRAM) {
            return Ok(NetStep::Return(EOPNOTSUPP));
        }
        let Some(fd) = self.alloc_fd_number() else {
            return Ok(NetStep::Return(EMFILE));
        };
        match self.net.mode {
            LinuxNetMode::Disabled => Ok(NetStep::Return(EACCES)),
            LinuxNetMode::Mock => {
                let decision = self.invoke_mock_hook(MockNetEvent::Socket {
                    fd,
                    domain,
                    sock_type,
                    protocol: proto_raw as u32,
                })?;
                if let MockNetAction::OverrideErrno(err) = decision {
                    return Ok(NetStep::Return(err));
                }
                self.net
                    .mock
                    .create_socket(fd, domain, sock_type, proto_raw as u32);
                if cloexec {
                    self.set_fd_cloexec(fd, true);
                }
                if nonblock {
                    self.set_fd_nonblock(fd, true);
                }
                Ok(NetStep::Return(i64::from(fd)))
            }
            LinuxNetMode::Host => {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    self.net.host.create_socket(fd, domain, sock_type, nonblock);
                    if cloexec {
                        self.set_fd_cloexec(fd, true);
                    }
                    if nonblock {
                        self.set_fd_nonblock(fd, true);
                    }
                    Ok(NetStep::Return(i64::from(fd)))
                }
                #[cfg(target_arch = "wasm32")]
                {
                    Ok(NetStep::Return(EACCES))
                }
            }
        }
    }

    fn sys_socketpair(
        &mut self,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        args: &[u64; 6],
    ) -> Result<NetStep, EmuExit> {
        let space = isa.default_space;
        let endian = isa.endian;
        let domain = args[0] as u32;
        let type_raw = args[1];
        let proto_raw = args[2];
        let sv_addr = args[3];
        let sock_type = (type_raw & SOCK_TYPE_MASK) as u32;
        let nonblock = (type_raw & SOCK_NONBLOCK) != 0;
        let cloexec = (type_raw & SOCK_CLOEXEC) != 0;
        if self.net.mode == LinuxNetMode::Disabled
            && !(self.net.allow_disabled_unix_socketpair && domain == AF_UNIX)
        {
            return Ok(NetStep::Return(EACCES));
        }
        if self.net.mode == LinuxNetMode::Host
            && (self.secure
                || self.sandbox_policy == crate::linux_user_config::HostFsPolicy::DeniedBySandbox)
        {
            return Ok(NetStep::Return(EACCES));
        }
        if domain != AF_UNIX {
            return Ok(NetStep::Return(EOPNOTSUPP));
        }
        if !matches!(sock_type, SOCK_STREAM | SOCK_DGRAM) {
            return Ok(NetStep::Return(EOPNOTSUPP));
        }
        let Some(fd0) = self.alloc_fd_number() else {
            return Ok(NetStep::Return(EMFILE));
        };
        let Some(fd1) = self.alloc_fd_number_skipping(fd0) else {
            return Ok(NetStep::Return(EMFILE));
        };
        let mut raw = [0u8; 8];
        let (b0, b1) = match endian {
            Endianness::Little => ((fd0 as u32).to_le_bytes(), (fd1 as u32).to_le_bytes()),
            Endianness::Big => ((fd0 as u32).to_be_bytes(), (fd1 as u32).to_be_bytes()),
        };
        raw[0..4].copy_from_slice(&b0);
        raw[4..8].copy_from_slice(&b1);
        let dst = Address::new(space, sv_addr);
        let undo = mmu.capture_undo(dst, 8);
        if mmu.write_bytes(dst, &raw).is_err() {
            mmu.restore_undo(&undo);
            return Ok(NetStep::Return(EFAULT));
        }
        let res = match self.net.mode {
            LinuxNetMode::Disabled | LinuxNetMode::Mock => {
                self.net
                    .mock
                    .create_socketpair(fd0, fd1, domain, sock_type, proto_raw as u32);
                0
            }
            LinuxNetMode::Host => {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let r = self
                        .net
                        .host
                        .create_socketpair(fd0, fd1, domain, sock_type, nonblock);
                    if r < 0 {
                        mmu.restore_undo(&undo);
                    }
                    r
                }
                #[cfg(target_arch = "wasm32")]
                {
                    mmu.restore_undo(&undo);
                    EACCES
                }
            }
        };
        if res == 0 {
            for fd in [fd0, fd1] {
                if cloexec {
                    self.set_fd_cloexec(fd, true);
                }
                if nonblock {
                    self.set_fd_nonblock(fd, true);
                }
            }
        }
        Ok(NetStep::Return(res))
    }

    fn sys_bind(
        &mut self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        endian: Endianness,
        fd: i32,
        addr_ptr: u64,
        addr_len: u64,
    ) -> Result<NetStep, EmuExit> {
        if !self.net.is_socket_fd(fd) {
            return Ok(NetStep::Return(if self.is_valid_fd(fd) {
                ENOTSOCK
            } else {
                EBADF
            }));
        }
        let addr = match read_guest_sockaddr(mmu, space, endian, addr_ptr, addr_len) {
            Ok(a) => a,
            Err(e) => return Ok(NetStep::Return(e)),
        };
        if self.net.mock.contains_fd(fd) {
            let decision = self.invoke_mock_hook(MockNetEvent::Bind {
                fd,
                addr: addr.clone(),
            })?;
            if let MockNetAction::OverrideErrno(err) = decision {
                return Ok(NetStep::Return(err));
            }
            return Ok(NetStep::Return(self.net.mock.bind(fd, addr)));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            Ok(NetStep::Return(self.net.host.bind(fd, addr)))
        }
        #[cfg(target_arch = "wasm32")]
        {
            Ok(NetStep::Return(EBADF))
        }
    }

    fn sys_listen(&mut self, fd: i32, backlog: i32) -> Result<NetStep, EmuExit> {
        if !self.net.is_socket_fd(fd) {
            return Ok(NetStep::Return(if self.is_valid_fd(fd) {
                ENOTSOCK
            } else {
                EBADF
            }));
        }
        if self.net.mock.contains_fd(fd) {
            let decision = self.invoke_mock_hook(MockNetEvent::Listen { fd, backlog })?;
            if let MockNetAction::OverrideErrno(err) = decision {
                return Ok(NetStep::Return(err));
            }
            return Ok(NetStep::Return(self.net.mock.listen(fd, backlog)));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            Ok(NetStep::Return(self.net.host.listen(fd, backlog)))
        }
        #[cfg(target_arch = "wasm32")]
        {
            Ok(NetStep::Return(EBADF))
        }
    }

    fn sys_accept(
        &mut self,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        req: AcceptReq,
    ) -> Result<NetStep, EmuExit> {
        let AcceptReq {
            insn_addr,
            listen_fd,
            addr_ptr,
            addrlen_ptr,
            flags,
        } = req;
        if !self.net.is_socket_fd(listen_fd) {
            return Ok(NetStep::Return(if self.is_valid_fd(listen_fd) {
                ENOTSOCK
            } else {
                EBADF
            }));
        }
        let nonblock = (flags & SOCK_NONBLOCK) != 0;
        let cloexec = (flags & SOCK_CLOEXEC) != 0;
        let Some(new_fd) = self.alloc_fd_number() else {
            return Ok(NetStep::Return(EMFILE));
        };
        let accepted = if self.net.mock.contains_fd(listen_fd) {
            match self.net.mock.accept(listen_fd, new_fd) {
                Ok(peer) => {
                    let decision = self.invoke_mock_hook(MockNetEvent::Accept {
                        listen_fd,
                        client_fd: new_fd,
                        peer: peer.clone(),
                    })?;
                    if let MockNetAction::OverrideErrno(err) = decision {
                        let _closed = self.net.mock.close(new_fd);
                        return Ok(NetStep::Return(err));
                    }
                    Ok(peer)
                }
                Err(EAGAIN)
                    if !self.is_fd_nonblock(listen_fd)
                        && self.try_coop_yield_blocked(cpu, mmu, isa, insn_addr)? =>
                {
                    return Ok(NetStep::Switched);
                }
                Err(e) => Err(e),
            }
        } else {
            #[cfg(not(target_arch = "wasm32"))]
            {
                self.net.host.accept(listen_fd, new_fd, nonblock)
            }
            #[cfg(target_arch = "wasm32")]
            {
                Err(EBADF)
            }
        };
        let peer = match accepted {
            Ok(p) => p,
            Err(e) => return Ok(NetStep::Return(e)),
        };
        if cloexec {
            self.set_fd_cloexec(new_fd, true);
        }
        if nonblock {
            self.set_fd_nonblock(new_fd, true);
        }
        if addr_ptr != 0
            && addrlen_ptr != 0
            && let Err(e) = write_guest_sockaddr(
                mmu,
                isa.default_space,
                isa.endian,
                addr_ptr,
                addrlen_ptr,
                &peer,
            )
        {
            let _closed = self.net.close_fd(new_fd);
            return Ok(NetStep::Return(e));
        }
        Ok(NetStep::Return(i64::from(new_fd)))
    }

    fn sys_connect(
        &mut self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        endian: Endianness,
        fd: i32,
        addr_ptr: u64,
        addr_len: u64,
    ) -> Result<NetStep, EmuExit> {
        if !self.net.is_socket_fd(fd) {
            return Ok(NetStep::Return(if self.is_valid_fd(fd) {
                ENOTSOCK
            } else {
                EBADF
            }));
        }
        let target = match read_guest_sockaddr(mmu, space, endian, addr_ptr, addr_len) {
            Ok(a) => a,
            Err(e) => return Ok(NetStep::Return(e)),
        };
        if self.net.mock.contains_fd(fd) {
            let decision = self.invoke_mock_hook(MockNetEvent::Connect {
                fd,
                addr: target.clone(),
            })?;
            return Ok(NetStep::Return(self.net.mock.connect(fd, target, decision)));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            Ok(NetStep::Return(self.net.host.connect(fd, target)))
        }
        #[cfg(target_arch = "wasm32")]
        {
            Ok(NetStep::Return(EBADF))
        }
    }

    fn sys_sendto(
        &mut self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        endian: Endianness,
        args: &[u64; 6],
    ) -> Result<NetStep, EmuExit> {
        let fd = args[0] as i32;
        if !self.net.is_socket_fd(fd) {
            return Ok(NetStep::Return(if self.is_valid_fd(fd) {
                ENOTSOCK
            } else {
                EBADF
            }));
        }
        if self.net.mock.is_dgram(fd) && args[2] > 65_535 {
            return Ok(NetStep::Return(EMSGSIZE));
        }
        let count = usize::try_from(args[2])
            .unwrap_or(MAX_NET_IO_CHUNK)
            .min(MAX_NET_IO_CHUNK);
        let mut data = vec![0u8; count];
        if count > 0
            && mmu
                .read_bytes(Address::new(space, args[1]), &mut data)
                .is_err()
        {
            return Ok(NetStep::Return(EFAULT));
        }
        let flags = args[3];
        let dest = if args[4] != 0 && args[5] > 0 {
            match read_guest_sockaddr(mmu, space, endian, args[4], args[5]) {
                Ok(a) => Some(a),
                Err(e) => return Ok(NetStep::Return(e)),
            }
        } else {
            None
        };
        self.socket_send_bytes(fd, &data, dest, flags)
    }

    /// Shared send path used by `sendto`, `sendmsg`, and `write`/`writev` on socket descriptors.
    pub(crate) fn socket_send_bytes(
        &mut self,
        fd: i32,
        data: &[u8],
        dest: Option<MockSockAddr>,
        flags: u64,
    ) -> Result<NetStep, EmuExit> {
        if self.net.mock.contains_fd(fd) {
            let peer = dest.clone().or_else(|| self.net.mock.peer_addr(fd));
            let decision = self.invoke_mock_hook(MockNetEvent::Send {
                fd,
                peer,
                data: data.to_vec(),
            })?;
            return Ok(NetStep::Return(
                self.net.mock.send(fd, data, dest, decision),
            ));
        }
        #[cfg(not(target_arch = "wasm32"))]
        if self.net.host.contains_fd(fd) {
            return Ok(NetStep::Return(self.net.host.send(fd, data, dest, flags)));
        }
        let _flags = flags;
        Ok(NetStep::Return(EBADF))
    }

    fn sys_recvfrom(
        &mut self,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        insn_addr: Address,
        args: &[u64; 6],
    ) -> Result<NetStep, EmuExit> {
        let fd = args[0] as i32;
        if !self.net.is_socket_fd(fd) {
            return Ok(NetStep::Return(if self.is_valid_fd(fd) {
                ENOTSOCK
            } else {
                EBADF
            }));
        }
        let buf_addr = args[1];
        let count = usize::try_from(args[2])
            .unwrap_or(MAX_NET_IO_CHUNK)
            .min(MAX_NET_IO_CHUNK);
        let flags = args[3];
        let src_ptr = args[4];
        let srclen_ptr = args[5];
        match self.socket_recv_bytes(
            cpu,
            mmu,
            isa,
            SockRecvReq {
                insn_addr,
                fd,
                max_len: count,
                flags,
            },
        )? {
            SocketRecvResult::Switched => Ok(NetStep::Switched),
            SocketRecvResult::Err(e) => Ok(NetStep::Return(e)),
            SocketRecvResult::Data(bytes, peer) => {
                if !bytes.is_empty()
                    && mmu
                        .write_bytes(Address::new(isa.default_space, buf_addr), &bytes)
                        .is_err()
                {
                    return Ok(NetStep::Return(EFAULT));
                }
                if src_ptr != 0
                    && srclen_ptr != 0
                    && let Some(ref addr) = peer
                    && let Err(e) = write_guest_sockaddr(
                        mmu,
                        isa.default_space,
                        isa.endian,
                        src_ptr,
                        srclen_ptr,
                        addr,
                    )
                {
                    return Ok(NetStep::Return(e));
                }
                Ok(NetStep::Return(bytes.len() as i64))
            }
        }
    }

    /// Shared receive path used by `recvfrom`, `recvmsg`, and `read` on socket descriptors.
    pub(crate) fn socket_recv_bytes(
        &mut self,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        req: SockRecvReq,
    ) -> Result<SocketRecvResult, EmuExit> {
        let SockRecvReq {
            insn_addr,
            fd,
            max_len,
            flags,
        } = req;
        let nonblock = self.is_fd_nonblock(fd) || (flags & MSG_DONTWAIT != 0);
        if self.net.mock.contains_fd(fd) {
            let peer = self.net.mock.peer_addr(fd);
            let decision = self.invoke_mock_hook(MockNetEvent::Recv { fd, peer, max_len })?;
            return match self.net.mock.recv(fd, max_len, flags, decision) {
                Ok((data, from)) => Ok(SocketRecvResult::Data(data, from)),
                Err(EAGAIN)
                    if !nonblock && self.try_coop_yield_blocked(cpu, mmu, isa, insn_addr)? =>
                {
                    Ok(SocketRecvResult::Switched)
                }
                Err(e) => Ok(SocketRecvResult::Err(e)),
            };
        }
        #[cfg(not(target_arch = "wasm32"))]
        if self.net.host.contains_fd(fd) {
            return match self.net.host.recv(fd, max_len, flags) {
                Ok((data, from)) => Ok(SocketRecvResult::Data(data, from)),
                Err(e) => Ok(SocketRecvResult::Err(e)),
            };
        }
        Ok(SocketRecvResult::Err(EBADF))
    }

    fn sys_shutdown(&mut self, fd: i32, how: i32) -> Result<NetStep, EmuExit> {
        if !self.net.is_socket_fd(fd) {
            return Ok(NetStep::Return(if self.is_valid_fd(fd) {
                ENOTSOCK
            } else {
                EBADF
            }));
        }
        if self.net.mock.contains_fd(fd) {
            let decision = self.invoke_mock_hook(MockNetEvent::Shutdown { fd, how })?;
            if let MockNetAction::OverrideErrno(err) = decision {
                return Ok(NetStep::Return(err));
            }
            return Ok(NetStep::Return(self.net.mock.shutdown(fd, how)));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            Ok(NetStep::Return(self.net.host.shutdown(fd, how)))
        }
        #[cfg(target_arch = "wasm32")]
        {
            Ok(NetStep::Return(EBADF))
        }
    }

    fn sys_setsockopt(
        &mut self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        endian: Endianness,
        args: &[u64; 6],
    ) -> NetStep {
        let fd = args[0] as i32;
        if !self.net.is_socket_fd(fd) {
            return NetStep::Return(if self.is_valid_fd(fd) {
                ENOTSOCK
            } else {
                EBADF
            });
        }
        let level = args[1] as i32;
        let optname = args[2] as i32;
        let optval = args[3];
        let optlen = args[4] as usize;
        let val = if optval != 0 && optlen >= 4 {
            match mmu.read_int(Address::new(space, optval), 4, endian) {
                Ok(v) => v as i32,
                Err(_fault) => return NetStep::Return(EFAULT),
            }
        } else {
            0
        };
        if self.net.mock.contains_fd(fd) {
            return NetStep::Return(self.net.mock.setsockopt(fd, level, optname, val));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            NetStep::Return(self.net.host.setsockopt(fd, level, optname, val))
        }
        #[cfg(target_arch = "wasm32")]
        {
            NetStep::Return(EBADF)
        }
    }

    fn sys_getsockopt(
        &mut self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        endian: Endianness,
        args: &[u64; 6],
    ) -> NetStep {
        let fd = args[0] as i32;
        if !self.net.is_socket_fd(fd) {
            return NetStep::Return(if self.is_valid_fd(fd) {
                ENOTSOCK
            } else {
                EBADF
            });
        }
        let level = args[1] as i32;
        let optname = args[2] as i32;
        let optval = args[3];
        let optlen_ptr = args[4];
        if optval == 0 || optlen_ptr == 0 {
            return NetStep::Return(EFAULT);
        }
        let Ok(cap_raw) = mmu.read_int(Address::new(space, optlen_ptr), 4, endian) else {
            return NetStep::Return(EFAULT);
        };
        let cap = cap_raw as i32;
        if cap < 4 {
            return NetStep::Return(EINVAL);
        }
        let res = if self.net.mock.contains_fd(fd) {
            self.net.mock.getsockopt(fd, level, optname)
        } else {
            #[cfg(not(target_arch = "wasm32"))]
            {
                self.net.host.getsockopt(fd, level, optname)
            }
            #[cfg(target_arch = "wasm32")]
            {
                Err(EBADF)
            }
        };
        match res {
            Ok(val) => {
                if mmu
                    .write_int(
                        Address::new(space, optval),
                        u128::from(val as u32),
                        4,
                        endian,
                    )
                    .is_err()
                    || mmu
                        .write_int(Address::new(space, optlen_ptr), 4, 4, endian)
                        .is_err()
                {
                    NetStep::Return(EFAULT)
                } else {
                    NetStep::Return(0)
                }
            }
            Err(e) => NetStep::Return(e),
        }
    }

    fn sys_get_sock_or_peer_name(
        &self,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        args: &[u64; 6],
        peer: bool,
    ) -> NetStep {
        let space = isa.default_space;
        let endian = isa.endian;
        let fd = args[0] as i32;
        let addr_ptr = args[1];
        let addrlen_ptr = args[2];
        if !self.net.is_socket_fd(fd) {
            return NetStep::Return(if self.is_valid_fd(fd) {
                ENOTSOCK
            } else {
                EBADF
            });
        }
        let addr = if self.net.mock.contains_fd(fd) {
            if peer {
                self.net.mock.peer_addr(fd)
            } else {
                self.net.mock.local_addr(fd)
            }
        } else {
            #[cfg(not(target_arch = "wasm32"))]
            {
                if peer {
                    self.net.host.peer_addr(fd)
                } else {
                    self.net.host.local_addr(fd)
                }
            }
            #[cfg(target_arch = "wasm32")]
            {
                None
            }
        };
        let Some(addr) = addr else {
            return NetStep::Return(if peer { ENOTCONN } else { EINVAL });
        };
        match write_guest_sockaddr(mmu, space, endian, addr_ptr, addrlen_ptr, &addr) {
            Ok(()) => NetStep::Return(0),
            Err(e) => NetStep::Return(e),
        }
    }
}

struct AcceptReq {
    insn_addr: Address,
    listen_fd: i32,
    addr_ptr: u64,
    addrlen_ptr: u64,
    flags: u64,
}

const fn insn_addr_args(insn_addr: Address, args: &[u64; 6], with_flags: bool) -> AcceptReq {
    AcceptReq {
        insn_addr,
        listen_fd: args[0] as i32,
        addr_ptr: args[1],
        addrlen_ptr: args[2],
        flags: if with_flags { args[3] } else { 0 },
    }
}

/// Request parameters for [`LinuxUserEnv::socket_recv_bytes`].
pub(crate) struct SockRecvReq {
    pub insn_addr: Address,
    pub fd: i32,
    pub max_len: usize,
    pub flags: u64,
}

/// Result of [`LinuxUserEnv::socket_recv_bytes`].
pub(crate) enum SocketRecvResult {
    Data(Vec<u8>, Option<MockSockAddr>),
    Err(i64),
    Switched,
}

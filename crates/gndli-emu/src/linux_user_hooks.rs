// SPDX-License-Identifier: MIT OR Apache-2.0
//! Public syscall interception, mock-network event interception, and structured syscall trace
//! log types for [`crate::linux_user::LinuxUserEnv`].
//!
//! Designed so external front-ends (`gndli run --lua`, `gndli-ffi`, test harnesses) can inspect
//! or override guest syscalls and in-memory mock sockets deterministically without host I/O.

use std::fmt;
use std::sync::{Arc, Mutex};

use gndli_core::ArchId;
use gndli_sleigh::IsaInfo;
use serde::{Deserialize, Serialize};

use crate::mem::SoftMmu;
use crate::state::CpuState;

/// Default hard cap on recorded [`MockNetEvent`] entries inside [`crate::linux_user::LinuxUserEnv`].
pub const DEFAULT_MAX_MOCK_NET_EVENTS: usize = 4_096;

/// Metadata describing one guest syscall delivered to [`SyscallHook`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SyscallEvent {
    /// Guest process ID.
    pub pid: u32,
    /// Guest thread ID.
    pub tid: u32,
    /// Guest instruction PC executing the syscall.
    pub pc: u64,
    /// Guest CPU architecture.
    pub arch: ArchId,
    /// Raw architecture-specific syscall number.
    pub num: u64,
    /// Canonical Linux syscall name (or `"unknown"`).
    pub name: String,
    /// Raw six syscall argument registers.
    pub args: [u64; 6],
}

/// Decision returned by [`SyscallHook::on_syscall_enter`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SyscallHookAction {
    /// Proceed with normal [`crate::linux_user::LinuxUserEnv`] syscall emulation.
    Continue,
    /// Replace the six syscall argument registers and continue normal emulation.
    OverrideArgs([u64; 6]),
    /// Skip normal emulation and immediately return this value (or negated errno) to the guest.
    OverrideReturn(i64),
    /// Immediately abort execution with [`crate::error::EmuExit::HostTrap`].
    Abort(String),
}

/// Strongly-typed socket address exposed by [`MockNetEvent`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum MockSockAddr {
    /// IPv4 address and host-byte-order port (`AF_INET`).
    Ipv4 {
        /// Four IPv4 octets.
        ip: [u8; 4],
        /// Port in host byte order.
        port: u16,
    },
    /// IPv6 address and host-byte-order port (`AF_INET6`).
    Ipv6 {
        /// Sixteen IPv6 octets.
        ip: [u8; 16],
        /// Port in host byte order.
        port: u16,
    },
    /// Unix domain socket path or abstract name (`AF_UNIX`).
    Unix {
        /// Filesystem path or `@abstract` identifier.
        path: String,
    },
    /// Unspecified or unbound address.
    Unspecified,
}

/// Strongly-typed mock-socket event emitted by the in-memory `LinuxNetMode::Mock` engine.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MockNetEvent {
    /// Guest called `socket(domain, sock_type, protocol)`.
    Socket {
        /// Allocated guest file descriptor.
        fd: i32,
        /// Address family (`AF_UNIX`, `AF_INET`, `AF_INET6`).
        domain: u32,
        /// Socket type (`SOCK_STREAM`, `SOCK_DGRAM`, masked of flags).
        sock_type: u32,
        /// Protocol number.
        protocol: u32,
    },
    /// Guest called `bind(fd, addr)`.
    Bind {
        /// Guest socket file descriptor.
        fd: i32,
        /// Local socket address.
        addr: MockSockAddr,
    },
    /// Guest called `listen(fd, backlog)`.
    Listen {
        /// Listening socket file descriptor.
        fd: i32,
        /// Requested backlog depth.
        backlog: i32,
    },
    /// Guest accepted an inbound connection on `listen_fd`.
    Accept {
        /// Listening socket file descriptor.
        listen_fd: i32,
        /// Newly accepted client socket file descriptor.
        client_fd: i32,
        /// Connected peer address.
        peer: MockSockAddr,
    },
    /// Guest called `connect(fd, addr)`.
    Connect {
        /// Guest socket file descriptor.
        fd: i32,
        /// Target peer address.
        addr: MockSockAddr,
    },
    /// Guest sent bytes via `send`/`sendto`/`sendmsg`/`write`.
    Send {
        /// Guest socket file descriptor.
        fd: i32,
        /// Destination peer address (if known or supplied to `sendto`).
        peer: Option<MockSockAddr>,
        /// Payload bytes sent by the guest.
        data: Vec<u8>,
    },
    /// Guest attempted to receive up to `max_len` bytes via `recv`/`recvfrom`/`recvmsg`/`read`.
    Recv {
        /// Guest socket file descriptor.
        fd: i32,
        /// Connected peer address, if any.
        peer: Option<MockSockAddr>,
        /// Maximum bytes requested by the guest.
        max_len: usize,
    },
    /// Guest called `shutdown(fd, how)`.
    Shutdown {
        /// Guest socket file descriptor.
        fd: i32,
        /// Shutdown mode (`SHUT_RD`, `SHUT_WR`, `SHUT_RDWR`).
        how: i32,
    },
    /// Guest closed a mock socket descriptor.
    Close {
        /// Closed guest socket file descriptor.
        fd: i32,
    },
}

/// Decision returned by [`SyscallHook::on_mock_net`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MockNetAction {
    /// Proceed with the built-in in-memory mock network stack.
    Continue,
    /// Override the mock network operation with a raw Linux return value (or negated errno).
    OverrideErrno(i64),
    /// For `Recv`: deliver these synthetic bytes directly to the guest receive buffer.
    InjectRecv(Vec<u8>),
    /// Immediately abort emulation with [`crate::error::EmuExit::HostTrap`].
    Abort(String),
}

/// Pluggable syscall and mock-network hook attached to [`crate::linux_user::LinuxUserEnv`].
pub trait SyscallHook: Send + Sync {
    /// Invoked immediately before [`crate::linux_user::LinuxUserEnv`] dispatches a guest syscall.
    fn on_syscall_enter(
        &mut self,
        _event: &SyscallEvent,
        _cpu: &mut CpuState,
        _mmu: &mut SoftMmu,
        _isa: &IsaInfo,
    ) -> SyscallHookAction {
        SyscallHookAction::Continue
    }

    /// Invoked after a guest syscall finishes (returning `Some(new_ret)` overrides the result).
    fn on_syscall_exit(
        &mut self,
        _event: &SyscallEvent,
        _ret: i64,
        _cpu: &mut CpuState,
        _mmu: &mut SoftMmu,
        _isa: &IsaInfo,
    ) -> Option<i64> {
        None
    }

    /// Invoked for each socket operation executed under `LinuxNetMode::Mock`.
    fn on_mock_net(&mut self, _event: &MockNetEvent) -> MockNetAction {
        MockNetAction::Continue
    }
}

/// Shared handle to a [`SyscallHook`].
pub type SharedSyscallHook = Arc<Mutex<dyn SyscallHook>>;

/// One structured entry recorded in [`crate::linux_user::LinuxUserEnv::syscall_trace`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SyscallTraceEntry {
    /// Monotonic 0-based sequence number.
    pub seq: u64,
    /// Guest process ID.
    pub pid: u32,
    /// Guest thread ID.
    pub tid: u32,
    /// Guest instruction PC.
    pub pc: u64,
    /// Raw architecture-specific syscall number.
    pub num: u64,
    /// Canonical Linux syscall name.
    pub name: String,
    /// Six syscall arguments (after any `OverrideArgs` rewrite).
    pub args: [u64; 6],
    /// Return value delivered to the guest.
    pub ret: i64,
    /// `true` when [`SyscallHook`] overrode the return value.
    pub overridden: bool,
}

/// Cloneable, `Debug`-friendly slot holding an optional [`SharedSyscallHook`].
#[derive(Clone, Default)]
pub(crate) struct SyscallHookSlot {
    inner: Option<SharedSyscallHook>,
}

impl fmt::Debug for SyscallHookSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SyscallHookSlot")
            .field("attached", &self.inner.is_some())
            .finish()
    }
}

impl SyscallHookSlot {
    pub fn set(&mut self, hook: Option<SharedSyscallHook>) {
        self.inner = hook;
    }

    pub const fn is_some(&self) -> bool {
        self.inner.is_some()
    }

    pub fn on_enter(
        &self,
        event: &SyscallEvent,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
    ) -> SyscallHookAction {
        let Some(ref shared) = self.inner else {
            return SyscallHookAction::Continue;
        };
        match shared.lock() {
            Ok(mut guard) => guard.on_syscall_enter(event, cpu, mmu, isa),
            Err(poisoned) => SyscallHookAction::Abort(format!("syscall hook poisoned: {poisoned}")),
        }
    }

    pub fn on_exit(
        &self,
        event: &SyscallEvent,
        ret: i64,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
    ) -> Option<i64> {
        let shared = self.inner.as_ref()?;
        match shared.lock() {
            Ok(mut guard) => guard.on_syscall_exit(event, ret, cpu, mmu, isa),
            Err(_poisoned) => None,
        }
    }

    pub fn on_mock_net(&self, event: &MockNetEvent) -> MockNetAction {
        let Some(ref shared) = self.inner else {
            return MockNetAction::Continue;
        };
        match shared.lock() {
            Ok(mut guard) => guard.on_mock_net(event),
            Err(poisoned) => MockNetAction::Abort(format!("syscall hook poisoned: {poisoned}")),
        }
    }
}

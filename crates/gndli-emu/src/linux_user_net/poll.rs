// SPDX-License-Identifier: MIT OR Apache-2.0
//! Unified readiness querying and `poll`, `ppoll`, `select`, `pselect6`, `epoll_create1`,
//! `epoll_ctl`, `epoll_wait`, and `epoll_pwait` syscalls for [`LinuxUserEnv`].
//!
//! Handles ABI-accurate `struct epoll_event` layout (`12` bytes packed on `x86_64` vs `16` bytes
//! aligned on `aarch64`/`riscv64`/`arm`) and integrates with cooperative thread/process yielding.

use std::collections::BTreeMap;

use gndli_core::{Address, AddressSpaceId, ArchId, Endianness};
use gndli_sleigh::IsaInfo;

use crate::error::EmuExit;
use crate::linux_user::LinuxUserEnv;
use crate::linux_user_special_fds::SpecialFd;
use crate::mem::SoftMmu;
use crate::state::CpuState;

use super::{EBADF, EFAULT, EINVAL, EMFILE, NetStep, POLLERR, POLLHUP, POLLIN, POLLNVAL, POLLOUT};

const ENOENT: i64 = -2;
const EEXIST: i64 = -17;
const ELOOP: i64 = -40;
const EPOLL_CLOEXEC: u64 = 0x8_0000;
const EPOLL_CTL_ADD: i32 = 1;
const EPOLL_CTL_DEL: i32 = 2;
const EPOLL_CTL_MOD: i32 = 3;
const EP_MAX_NESTS: usize = 5;
const MAX_POLL_FDS: u64 = 1_024;
const MAX_SELECT_NFDS: usize = 1_024;
const MAX_EPOLL_EVENTS: usize = 1_024;

/// One interest-list entry registered with `epoll_ctl`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct EpollEntry {
    pub events: u32,
    pub data: u64,
}

/// One `epoll` instance owning its registered FD interest list.
#[derive(Clone, Debug, Default)]
pub(crate) struct EpollInstance {
    pub entries: BTreeMap<i32, EpollEntry>,
}

/// Per-ABI byte layout of `struct epoll_event`.
struct EpollEventLayout {
    size: usize,
    data_off: usize,
}

const fn epoll_event_layout(arch: ArchId) -> EpollEventLayout {
    // x86-64 marks `struct epoll_event` `EPOLL_PACKED` (12 bytes); AArch64/RISC-V/ARM pad to 16.
    match arch {
        ArchId::X86_64 => EpollEventLayout {
            size: 12,
            data_off: 4,
        },
        _ => EpollEventLayout {
            size: 16,
            data_off: 8,
        },
    }
}

impl LinuxUserEnv {
    /// Compute current `POLL*` readiness flags across every descriptor type (`stdio`, files,
    /// pipes, mock/host sockets, `eventfd`, `timerfd`, `signalfd`, `memfd`, `epoll`).
    pub(crate) fn fd_readiness(&self, fd: i32, icount: u64) -> u32 {
        let mut visited = Vec::new();
        self.fd_readiness_bounded(fd, icount, 0, &mut visited)
    }

    fn fd_readiness_bounded(
        &self,
        fd: i32,
        icount: u64,
        depth: usize,
        visited: &mut Vec<i32>,
    ) -> u32 {
        if fd < 0 {
            return 0;
        }
        if let Some(bits) = self.net.mock.readiness(fd) {
            return bits;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(bits) = self.net.host.readiness(fd) {
            return bits;
        }
        if let Some(pipe_bits) = self.procs.pipe_readiness(fd) {
            return pipe_bits;
        }
        if let Some(sfd) = self.special_fds.fds.get(&fd) {
            return match sfd {
                SpecialFd::Event(ev) => {
                    let mut b = 0u32;
                    if ev.counter > 0 {
                        b |= POLLIN;
                    }
                    if ev.counter < u64::MAX - 1 {
                        b |= POLLOUT;
                    }
                    b
                }
                SpecialFd::Timer(timer) => {
                    let now_ns = self.current_clock_ns(icount);
                    if timer.pending_expirations(now_ns) > 0 {
                        POLLIN
                    } else {
                        0
                    }
                }
                SpecialFd::Signal(sig) => {
                    if !sig.pending.is_empty() {
                        POLLIN
                    } else {
                        0
                    }
                }
                SpecialFd::MemFd(_) => POLLIN | POLLOUT,
            };
        }
        if self.fs.files.contains_key(&fd) {
            return POLLIN | POLLOUT;
        }
        if let Some(inst) = self.net.epolls.get(&fd) {
            if depth >= EP_MAX_NESTS || visited.contains(&fd) {
                return 0;
            }
            visited.push(fd);
            let any_ready = inst.entries.iter().any(|(&target_fd, entry)| {
                let mask = entry.events | POLLERR | POLLHUP;
                (self.fd_readiness_bounded(target_fd, icount, depth + 1, visited) & mask) != 0
            });
            let _popped = visited.pop();
            return if any_ready { POLLIN } else { 0 };
        }
        if self.stdio_is_open(fd) {
            return match fd {
                0 => {
                    if self.stdin_pos < self.stdin.len() || self.stdio.stdin.is_some() {
                        POLLIN
                    } else {
                        // Buffered stdin at EOF reports POLLIN so blocking readers observe EOF promptly.
                        POLLIN | POLLHUP
                    }
                }
                1 | 2 => POLLOUT,
                _ => POLLNVAL,
            };
        }
        POLLNVAL
    }

    /// Reject epoll graph cycles (`ELOOP`) and nesting beyond `EP_MAX_NESTS` (`EINVAL`).
    fn validate_epoll_nesting(&self, epfd: i32, target_fd: i32) -> Result<(), i64> {
        if !self.net.epolls.contains_key(&target_fd) {
            return Ok(());
        }
        // 1. Cycle detection: check whether `epfd` is reachable from `target_fd`.
        let mut stack = vec![target_fd];
        let mut seen = Vec::new();
        while let Some(cur) = stack.pop() {
            if cur == epfd {
                return Err(ELOOP);
            }
            if seen.contains(&cur) {
                continue;
            }
            seen.push(cur);
            if let Some(inst) = self.net.epolls.get(&cur) {
                for &child in inst.entries.keys() {
                    if self.net.epolls.contains_key(&child) {
                        stack.push(child);
                    }
                }
            }
        }
        // 2. Depth check: ancestor depth of `epfd` + 1 + subtree depth of `target_fd` <= EP_MAX_NESTS.
        let mut down_vis = Vec::new();
        let down = self.epoll_subtree_depth(target_fd, &mut down_vis);
        let mut up_vis = Vec::new();
        let up = self.epoll_ancestor_depth(epfd, &mut up_vis);
        if up.saturating_add(1).saturating_add(down) > EP_MAX_NESTS {
            return Err(EINVAL);
        }
        Ok(())
    }

    fn epoll_subtree_depth(&self, fd: i32, visited: &mut Vec<i32>) -> usize {
        if visited.contains(&fd) {
            return 0;
        }
        let Some(inst) = self.net.epolls.get(&fd) else {
            return 0;
        };
        visited.push(fd);
        let mut max_child = 0usize;
        for &child in inst.entries.keys() {
            if self.net.epolls.contains_key(&child) {
                let d = 1usize.saturating_add(self.epoll_subtree_depth(child, visited));
                if d > max_child {
                    max_child = d;
                }
            }
        }
        let _popped = visited.pop();
        max_child
    }

    fn epoll_ancestor_depth(&self, fd: i32, visited: &mut Vec<i32>) -> usize {
        if visited.contains(&fd) {
            return 0;
        }
        visited.push(fd);
        let mut max_parent = 0usize;
        for (&parent_fd, inst) in &self.net.epolls {
            if inst.entries.contains_key(&fd) {
                let d = 1usize.saturating_add(self.epoll_ancestor_depth(parent_fd, visited));
                if d > max_parent {
                    max_parent = d;
                }
            }
        }
        let _popped = visited.pop();
        max_parent
    }

    pub(crate) fn sys_poll(
        &mut self,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        insn_addr: Address,
        args: &[u64; 6],
        is_ppoll: bool,
    ) -> Result<NetStep, EmuExit> {
        let fds_addr = args[0];
        let nfds = args[1];
        let timeout_arg = args[2];
        let space = isa.default_space;
        let endian = isa.endian;
        let count = nfds.min(MAX_POLL_FDS);
        let mut entries: Vec<(u64, i32, u16)> = Vec::with_capacity(count as usize);
        for i in 0..count {
            let entry_addr = fds_addr.wrapping_add(i * 8);
            let Ok(fd_raw) = mmu.read_int(Address::new(space, entry_addr), 4, endian) else {
                return Ok(NetStep::Return(EFAULT));
            };
            let Ok(ev_raw) = mmu.read_int(Address::new(space, entry_addr + 4), 2, endian) else {
                return Ok(NetStep::Return(EFAULT));
            };
            entries.push((entry_addr, fd_raw as i32, ev_raw as u16));
        }

        let icount = cpu.icount;
        let mut ready = 0i64;
        let mut revents_out = Vec::with_capacity(entries.len());
        for &(_entry_addr, fd, events) in &entries {
            let rev = if fd < 0 {
                0u16
            } else {
                let raw = self.fd_readiness(fd, icount);
                let mask = u32::from(events) | POLLERR | POLLHUP | POLLNVAL;
                (raw & mask) as u16
            };
            if rev != 0 {
                ready += 1;
            }
            revents_out.push(rev);
        }

        let may_block = if is_ppoll {
            timeout_arg == 0 || !timespec_is_zero(mmu, space, timeout_arg, isa)
        } else {
            (timeout_arg as i32) != 0
        };
        if ready == 0 && may_block && self.try_coop_yield_blocked(cpu, mmu, isa, insn_addr)? {
            return Ok(NetStep::Switched);
        }

        for ((entry_addr, _, _), rev) in entries.into_iter().zip(revents_out) {
            if mmu
                .write_int(
                    Address::new(space, entry_addr + 6),
                    u128::from(rev),
                    2,
                    endian,
                )
                .is_err()
            {
                return Ok(NetStep::Return(EFAULT));
            }
        }
        Ok(NetStep::Return(ready))
    }

    pub(crate) fn sys_select(
        &mut self,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        insn_addr: Address,
        args: &[u64; 6],
    ) -> Result<NetStep, EmuExit> {
        let space = isa.default_space;
        let nfds_raw = args[0] as i32;
        if nfds_raw < 0 {
            return Ok(NetStep::Return(EINVAL));
        }
        let nfds = (nfds_raw as usize).min(MAX_SELECT_NFDS);
        let bytes = nfds.div_ceil(8);
        let read_addr = args[1];
        let write_addr = args[2];
        let except_addr = args[3];
        let mut r_in = read_fd_set(mmu, space, read_addr, bytes)?;
        let mut w_in = read_fd_set(mmu, space, write_addr, bytes)?;
        let mut x_in = read_fd_set(mmu, space, except_addr, bytes)?;
        let mut r_out = vec![0u8; bytes];
        let mut w_out = vec![0u8; bytes];
        let mut x_out = vec![0u8; bytes];

        let icount = cpu.icount;
        let mut ready = 0i64;
        for fd in 0..nfds {
            let byte_idx = fd / 8;
            let bit = 1u8 << (fd % 8);
            let want_r = r_in.as_ref().is_some_and(|b| (b[byte_idx] & bit) != 0);
            let want_w = w_in.as_ref().is_some_and(|b| (b[byte_idx] & bit) != 0);
            let want_x = x_in.as_ref().is_some_and(|b| (b[byte_idx] & bit) != 0);
            if !want_r && !want_w && !want_x {
                continue;
            }
            let st = self.fd_readiness(fd as i32, icount);
            if st == POLLNVAL {
                return Ok(NetStep::Return(EBADF));
            }
            if want_r && (st & (POLLIN | POLLHUP | POLLERR)) != 0 {
                r_out[byte_idx] |= bit;
                ready += 1;
            }
            if want_w && (st & (POLLOUT | POLLERR)) != 0 {
                w_out[byte_idx] |= bit;
                ready += 1;
            }
            if want_x && (st & POLLERR) != 0 {
                x_out[byte_idx] |= bit;
                ready += 1;
            }
        }
        if ready == 0
            && (args[4] == 0 || !timespec_is_zero(mmu, space, args[4], isa))
            && self.try_coop_yield_blocked(cpu, mmu, isa, insn_addr)?
        {
            return Ok(NetStep::Switched);
        }
        if let Some(ref mut _b) = r_in
            && bytes > 0
            && mmu
                .write_bytes(Address::new(space, read_addr), &r_out)
                .is_err()
        {
            return Ok(NetStep::Return(EFAULT));
        }
        if let Some(ref mut _b) = w_in
            && bytes > 0
            && mmu
                .write_bytes(Address::new(space, write_addr), &w_out)
                .is_err()
        {
            return Ok(NetStep::Return(EFAULT));
        }
        if let Some(ref mut _b) = x_in
            && bytes > 0
            && mmu
                .write_bytes(Address::new(space, except_addr), &x_out)
                .is_err()
        {
            return Ok(NetStep::Return(EFAULT));
        }
        Ok(NetStep::Return(ready))
    }

    pub(crate) fn sys_epoll_create1(&mut self, flags: u64) -> i64 {
        if flags & !EPOLL_CLOEXEC != 0 {
            return EINVAL;
        }
        let Some(fd) = self.alloc_fd_number() else {
            return EMFILE;
        };
        let _prev = self.net.epolls.insert(fd, EpollInstance::default());
        if flags & EPOLL_CLOEXEC != 0 {
            self.set_fd_cloexec(fd, true);
        }
        i64::from(fd)
    }

    pub(crate) fn sys_epoll_ctl(
        &mut self,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        args: &[u64; 6],
    ) -> i64 {
        let epfd = args[0] as i32;
        let op = args[1] as i32;
        let target_fd = args[2] as i32;
        let event_ptr = args[3];
        if !self.net.epolls.contains_key(&epfd) {
            return if self.is_valid_fd(epfd) {
                EINVAL
            } else {
                EBADF
            };
        }
        if target_fd == epfd {
            return EINVAL;
        }
        if !self.is_valid_fd(target_fd) {
            return EBADF;
        }
        let layout = epoll_event_layout(isa.arch);
        let read_entry = |mmu: &mut SoftMmu| -> Result<EpollEntry, i64> {
            if event_ptr == 0 {
                return Err(EFAULT);
            }
            let mut raw = vec![0u8; layout.size];
            mmu.read_bytes(Address::new(isa.default_space, event_ptr), &mut raw)
                .map_err(|_fault| EFAULT)?;
            let ev_arr = [raw[0], raw[1], raw[2], raw[3]];
            let d = layout.data_off;
            let data_arr = [
                raw[d],
                raw[d + 1],
                raw[d + 2],
                raw[d + 3],
                raw[d + 4],
                raw[d + 5],
                raw[d + 6],
                raw[d + 7],
            ];
            let (events, data) = match isa.endian {
                Endianness::Little => (u32::from_le_bytes(ev_arr), u64::from_le_bytes(data_arr)),
                Endianness::Big => (u32::from_be_bytes(ev_arr), u64::from_be_bytes(data_arr)),
            };
            Ok(EpollEntry { events, data })
        };
        if op == EPOLL_CTL_ADD
            && let Err(e) = self.validate_epoll_nesting(epfd, target_fd)
        {
            return e;
        }
        let Some(inst) = self.net.epolls.get_mut(&epfd) else {
            return EBADF;
        };
        match op {
            EPOLL_CTL_ADD => {
                if inst.entries.contains_key(&target_fd) {
                    return EEXIST;
                }
                match read_entry(mmu) {
                    Ok(ent) => {
                        let _prev = inst.entries.insert(target_fd, ent);
                        0
                    }
                    Err(e) => e,
                }
            }
            EPOLL_CTL_MOD => {
                if !inst.entries.contains_key(&target_fd) {
                    return ENOENT;
                }
                match read_entry(mmu) {
                    Ok(ent) => {
                        let _prev = inst.entries.insert(target_fd, ent);
                        0
                    }
                    Err(e) => e,
                }
            }
            EPOLL_CTL_DEL => {
                if inst.entries.remove(&target_fd).is_some() {
                    0
                } else {
                    ENOENT
                }
            }
            _ => EINVAL,
        }
    }

    pub(crate) fn sys_epoll_wait(
        &mut self,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        insn_addr: Address,
        args: &[u64; 6],
    ) -> Result<NetStep, EmuExit> {
        let epfd = args[0] as i32;
        let events_ptr = args[1];
        let maxevents_raw = args[2] as i32;
        let timeout_ms = args[3] as i32;
        if maxevents_raw <= 0 {
            return Ok(NetStep::Return(EINVAL));
        }
        let maxevents = (maxevents_raw as usize).min(MAX_EPOLL_EVENTS);
        let Some(entries) = self.net.epolls.get(&epfd).map(|inst| inst.entries.clone()) else {
            return Ok(NetStep::Return(if self.is_valid_fd(epfd) {
                EINVAL
            } else {
                EBADF
            }));
        };
        let icount = cpu.icount;
        let mut ready: Vec<(u32, u64)> = Vec::new();
        for (target_fd, entry) in entries {
            if ready.len() >= maxevents {
                break;
            }
            let st = self.fd_readiness(target_fd, icount);
            if st == POLLNVAL {
                continue;
            }
            let mask = entry.events | POLLERR | POLLHUP;
            let matched = st & mask;
            if matched != 0 {
                ready.push((matched, entry.data));
            }
        }
        if ready.is_empty()
            && timeout_ms != 0
            && self.try_coop_yield_blocked(cpu, mmu, isa, insn_addr)?
        {
            return Ok(NetStep::Switched);
        }
        if !ready.is_empty() {
            if events_ptr == 0 {
                return Ok(NetStep::Return(EFAULT));
            }
            let layout = epoll_event_layout(isa.arch);
            let mut out = vec![0u8; ready.len() * layout.size];
            for (idx, &(ev, data)) in ready.iter().enumerate() {
                let off = idx * layout.size;
                let (ev_b, d_b) = match isa.endian {
                    Endianness::Little => (ev.to_le_bytes(), data.to_le_bytes()),
                    Endianness::Big => (ev.to_be_bytes(), data.to_be_bytes()),
                };
                out[off..off + 4].copy_from_slice(&ev_b);
                out[off + layout.data_off..off + layout.data_off + 8].copy_from_slice(&d_b);
            }
            if mmu
                .write_bytes(Address::new(isa.default_space, events_ptr), &out)
                .is_err()
            {
                return Ok(NetStep::Return(EFAULT));
            }
        }
        Ok(NetStep::Return(ready.len() as i64))
    }
}

fn read_fd_set(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    addr: u64,
    bytes: usize,
) -> Result<Option<Vec<u8>>, EmuExit> {
    if addr == 0 {
        return Ok(None);
    }
    if bytes == 0 {
        return Ok(Some(Vec::new()));
    }
    let mut buf = vec![0u8; bytes];
    if mmu.read_bytes(Address::new(space, addr), &mut buf).is_err() {
        return Ok(None);
    }
    Ok(Some(buf))
}

fn timespec_is_zero(mmu: &mut SoftMmu, space: AddressSpaceId, addr: u64, isa: &IsaInfo) -> bool {
    let word = if isa.addr_bits <= 32 { 4 } else { 8 };
    let Ok(s) = mmu.read_int(Address::new(space, addr), word, isa.endian) else {
        return false;
    };
    let Ok(ns) = mmu.read_int(
        Address::new(space, addr.wrapping_add(word as u64)),
        word,
        isa.endian,
    ) else {
        return false;
    };
    s == 0 && ns == 0
}

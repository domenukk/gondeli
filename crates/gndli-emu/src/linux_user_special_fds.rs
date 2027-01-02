// SPDX-License-Identifier: MIT OR Apache-2.0
//! Modern Linux virtual descriptors: `eventfd`/`eventfd2`, `timerfd_create`/`timerfd_settime`/
//! `timerfd_gettime`, `signalfd`/`signalfd4`, and `memfd_create` (with file seals and quota
//! accounting) for [`crate::linux_user::LinuxUserEnv`].
//!
//! Strictly `#![forbid(unsafe_code)]`, 100% deterministic when `limits.deterministic` is enabled,
//! and `wasm32`-clean.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

use gndli_core::{Address, AddressSpaceId, Endianness};

use crate::linux_user::{EBADF, EFAULT, EINVAL, LinuxUserEnv};
use crate::linux_user_threads::EAGAIN;
use crate::mem::SoftMmu;

const EMFILE: i64 = -24;
const ENOSPC: i64 = -28;
const EPERM: i64 = -1;

// `eventfd2` flags.
const EFD_SEMAPHORE: u64 = 1;
const EFD_NONBLOCK: u64 = 0x800;
const EFD_CLOEXEC: u64 = 0x8_0000;
const EFD_KNOWN_MASK: u64 = EFD_SEMAPHORE | EFD_NONBLOCK | EFD_CLOEXEC;

// `timerfd` flags.
const TFD_NONBLOCK: u64 = 0x800;
const TFD_CLOEXEC: u64 = 0x8_0000;
const TFD_TIMER_ABSTIME: u64 = 1;
const TFD_KNOWN_CREATE_MASK: u64 = TFD_NONBLOCK | TFD_CLOEXEC;
const CLOCK_REALTIME: u64 = 0;
const CLOCK_MONOTONIC: u64 = 1;
const CLOCK_BOOTTIME: u64 = 7;

// `signalfd4` flags.
const SFD_NONBLOCK: u64 = 0x800;
const SFD_CLOEXEC: u64 = 0x8_0000;
const SFD_KNOWN_MASK: u64 = SFD_NONBLOCK | SFD_CLOEXEC;
/// Size of Linux `struct signalfd_siginfo` (`128` bytes).
const SIGNALFD_SIGINFO_SIZE: usize = 128;

// `memfd_create` flags and `fcntl` seal bits.
const MFD_CLOEXEC: u64 = 1;
const MFD_ALLOW_SEALING: u64 = 2;
const MFD_NOEXEC_SEAL: u64 = 8;
const MFD_EXEC: u64 = 16;
const MFD_KNOWN_MASK: u64 = MFD_CLOEXEC | MFD_ALLOW_SEALING | MFD_NOEXEC_SEAL | MFD_EXEC;
/// `F_SEAL_SEAL` bit.
pub(crate) const F_SEAL_SEAL: u32 = 0x0001;
/// `F_SEAL_SHRINK` bit.
pub(crate) const F_SEAL_SHRINK: u32 = 0x0002;
/// `F_SEAL_GROW` bit.
pub(crate) const F_SEAL_GROW: u32 = 0x0004;
/// `F_SEAL_WRITE` bit.
pub(crate) const F_SEAL_WRITE: u32 = 0x0008;
const KNOWN_SEALS_MASK: u32 = F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_WRITE;

const NANOS_PER_SEC: u64 = 1_000_000_000;
const EVENTFD_WORD_BYTES: usize = 8;
const MAX_PENDING_SIGNALS: usize = 256;

/// State of one `eventfd` descriptor.
#[derive(Clone, Debug)]
pub(crate) struct EventFdState {
    pub counter: u64,
    pub semaphore: bool,
}

/// State of one `timerfd` descriptor.
#[derive(Clone, Debug)]
pub(crate) struct TimerFdState {
    /// Expiration timestamp in virtual/monotonic nanoseconds (`0` = disarmed).
    pub next_expire_ns: u64,
    /// Repeat interval in nanoseconds (`0` = one-shot).
    pub interval_ns: u64,
}

impl TimerFdState {
    /// Compute the number of elapsed expirations at `now_ns` without mutating state.
    pub const fn pending_expirations(&self, now_ns: u64) -> u64 {
        if self.next_expire_ns == 0 || now_ns < self.next_expire_ns {
            return 0;
        }
        match (now_ns - self.next_expire_ns).checked_div(self.interval_ns) {
            Some(extra) => 1 + extra,
            None => 1,
        }
    }

    /// Consume all pending expirations at `now_ns` and advance `next_expire_ns`.
    pub fn take_expirations(&mut self, now_ns: u64) -> u64 {
        let count = self.pending_expirations(now_ns);
        if count == 0 {
            return 0;
        }
        if self.interval_ns == 0 {
            self.next_expire_ns = 0;
        } else {
            self.next_expire_ns = self
                .next_expire_ns
                .saturating_add(count.saturating_mul(self.interval_ns));
        }
        count
    }

    /// Remaining nanoseconds until next expiration (`0` if disarmed or already expired).
    pub const fn remaining_ns(&self, now_ns: u64) -> u64 {
        if self.next_expire_ns == 0 {
            0
        } else {
            self.next_expire_ns.saturating_sub(now_ns)
        }
    }
}

/// Queued signal record delivered by `signalfd4`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SignalRecord {
    pub signo: u32,
    pub pid: u32,
    pub uid: u32,
}

/// State of one `signalfd` descriptor.
#[derive(Clone, Debug)]
pub(crate) struct SignalFdState {
    pub mask: u64,
    pub pending: VecDeque<SignalRecord>,
}

/// Backing storage of one `memfd_create` anonymous memory file (shared across `dup`/`fork`).
#[derive(Clone, Debug)]
pub(crate) struct MemFdBacking {
    pub data: Arc<Vec<u8>>,
    pub seals: u32,
    pub allow_sealing: bool,
}

/// Open descriptor handle referencing a [`MemFdBacking`] at an independent file offset.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MemFdHandle {
    pub id: u64,
    pub pos: u64,
}

/// One modern special Linux descriptor kind.
#[derive(Clone, Debug)]
pub(crate) enum SpecialFd {
    Event(EventFdState),
    Timer(TimerFdState),
    Signal(SignalFdState),
    MemFd(MemFdHandle),
}

/// Collection of special Linux descriptors owned by [`LinuxUserEnv`].
#[derive(Clone, Debug, Default)]
pub(crate) struct SpecialFdTable {
    pub fds: BTreeMap<i32, SpecialFd>,
    pub memfds: BTreeMap<u64, MemFdBacking>,
    pub next_memfd_id: u64,
}

impl SpecialFdTable {
    pub fn deliver_signal(&mut self, signo: u32, pid: u32, uid: u32) -> bool {
        if signo == 0 || signo > 64 {
            return false;
        }
        let bit = 1u64 << (signo - 1);
        let mut delivered = false;
        for sfd in self.fds.values_mut() {
            if let SpecialFd::Signal(st) = sfd
                && (st.mask & bit) != 0
            {
                if st.pending.len() < MAX_PENDING_SIGNALS {
                    st.pending.push_back(SignalRecord { signo, pid, uid });
                }
                delivered = true;
            }
        }
        delivered
    }

    pub fn close_fd(&mut self, fd: i32, release_quota: &mut dyn FnMut(usize)) {
        if let Some(SpecialFd::MemFd(handle)) = self.fds.remove(&fd) {
            let still_open = self
                .fds
                .values()
                .any(|f| matches!(f, SpecialFd::MemFd(h) if h.id == handle.id));
            if !still_open && let Some(backing) = self.memfds.remove(&handle.id) {
                release_quota(backing.data.len());
            }
        }
    }
}

fn read_timespec_ns(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    addr: u64,
    word: usize,
    endian: Endianness,
) -> Result<u64, i64> {
    let sec_raw = mmu
        .read_int(Address::new(space, addr), word, endian)
        .map_err(|_fault| EFAULT)?;
    let nsec_raw = mmu
        .read_int(
            Address::new(space, addr.wrapping_add(word as u64)),
            word,
            endian,
        )
        .map_err(|_fault| EFAULT)?;
    let sec = if word <= 4 {
        i64::from(sec_raw as u32 as i32)
    } else {
        sec_raw as i64
    };
    let nsec = if word <= 4 {
        i64::from(nsec_raw as u32 as i32)
    } else {
        nsec_raw as i64
    };
    if sec < 0 || !(0..NANOS_PER_SEC as i64).contains(&nsec) {
        return Err(EINVAL);
    }
    Ok((sec as u64)
        .saturating_mul(NANOS_PER_SEC)
        .saturating_add(nsec as u64))
}

fn write_timespec_ns(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    addr: u64,
    ns: u64,
    word: usize,
    endian: Endianness,
) -> Result<(), i64> {
    let secs = ns / NANOS_PER_SEC;
    let rem = ns % NANOS_PER_SEC;
    mmu.write_int(Address::new(space, addr), u128::from(secs), word, endian)
        .map_err(|_fault| EFAULT)?;
    mmu.write_int(
        Address::new(space, addr.wrapping_add(word as u64)),
        u128::from(rem),
        word,
        endian,
    )
    .map_err(|_fault| EFAULT)?;
    Ok(())
}

impl LinuxUserEnv {
    /// Current clock timestamp in nanoseconds (deterministic virtual `icount` when
    /// `limits.deterministic` is enabled).
    pub(crate) fn current_clock_ns(&self, icount: u64) -> u64 {
        if self.limits.deterministic {
            return icount;
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(icount, |d| d.as_nanos() as u64)
        }
        #[cfg(target_arch = "wasm32")]
        {
            icount
        }
    }

    pub(crate) fn sys_eventfd(&mut self, initval: u64, flags: u64) -> i64 {
        if flags & !EFD_KNOWN_MASK != 0 {
            return EINVAL;
        }
        let Some(fd) = self.alloc_fd_number() else {
            return EMFILE;
        };
        let state = EventFdState {
            counter: initval & u64::from(u32::MAX),
            semaphore: flags & EFD_SEMAPHORE != 0,
        };
        let _prev = self.special_fds.fds.insert(fd, SpecialFd::Event(state));
        if flags & EFD_CLOEXEC != 0 {
            self.set_fd_cloexec(fd, true);
        }
        if flags & EFD_NONBLOCK != 0 {
            self.set_fd_nonblock(fd, true);
        }
        i64::from(fd)
    }

    pub(crate) fn sys_timerfd_create(&mut self, clock_id: u64, flags: u64) -> i64 {
        if !matches!(clock_id, CLOCK_REALTIME | CLOCK_MONOTONIC | CLOCK_BOOTTIME) {
            return EINVAL;
        }
        if flags & !TFD_KNOWN_CREATE_MASK != 0 {
            return EINVAL;
        }
        let Some(fd) = self.alloc_fd_number() else {
            return EMFILE;
        };
        let state = TimerFdState {
            next_expire_ns: 0,
            interval_ns: 0,
        };
        let _prev = self.special_fds.fds.insert(fd, SpecialFd::Timer(state));
        if flags & TFD_CLOEXEC != 0 {
            self.set_fd_cloexec(fd, true);
        }
        if flags & TFD_NONBLOCK != 0 {
            self.set_fd_nonblock(fd, true);
        }
        i64::from(fd)
    }

    pub(crate) fn sys_timerfd_settime(
        &mut self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        word: usize,
        endian: Endianness,
        icount: u64,
        args: &[u64; 6],
    ) -> i64 {
        let fd = args[0] as i32;
        let flags = args[1];
        let new_ptr = args[2];
        let old_ptr = args[3];
        if new_ptr == 0 {
            return EFAULT;
        }
        let now_ns = self.current_clock_ns(icount);
        let ts_bytes = (word * 2) as u64;
        let interval_ns = match read_timespec_ns(mmu, space, new_ptr, word, endian) {
            Ok(v) => v,
            Err(e) => return e,
        };
        let value_ns =
            match read_timespec_ns(mmu, space, new_ptr.wrapping_add(ts_bytes), word, endian) {
                Ok(v) => v,
                Err(e) => return e,
            };
        let Some(SpecialFd::Timer(timer)) = self.special_fds.fds.get_mut(&fd) else {
            return if self.is_valid_fd(fd) { EINVAL } else { EBADF };
        };
        let prev_interval = timer.interval_ns;
        let prev_rem = timer.remaining_ns(now_ns);
        if value_ns == 0 {
            timer.next_expire_ns = 0;
            timer.interval_ns = 0;
        } else if flags & TFD_TIMER_ABSTIME != 0 {
            timer.next_expire_ns = value_ns;
            timer.interval_ns = interval_ns;
        } else {
            timer.next_expire_ns = now_ns.saturating_add(value_ns);
            timer.interval_ns = interval_ns;
        }
        if old_ptr != 0
            && (write_timespec_ns(mmu, space, old_ptr, prev_interval, word, endian).is_err()
                || write_timespec_ns(
                    mmu,
                    space,
                    old_ptr.wrapping_add(ts_bytes),
                    prev_rem,
                    word,
                    endian,
                )
                .is_err())
        {
            return EFAULT;
        }
        0
    }

    pub(crate) fn sys_timerfd_gettime(
        &self,
        mmu: &mut SoftMmu,
        isa: &gndli_sleigh::IsaInfo,
        icount: u64,
        fd: i32,
        curr_ptr: u64,
    ) -> i64 {
        let space = isa.default_space;
        let word = if isa.addr_bits <= 32 { 4 } else { 8 };
        let endian = isa.endian;
        if curr_ptr == 0 {
            return EFAULT;
        }
        let Some(SpecialFd::Timer(timer)) = self.special_fds.fds.get(&fd) else {
            return if self.is_valid_fd(fd) { EINVAL } else { EBADF };
        };
        let now_ns = self.current_clock_ns(icount);
        let ts_bytes = (word * 2) as u64;
        if write_timespec_ns(mmu, space, curr_ptr, timer.interval_ns, word, endian).is_err()
            || write_timespec_ns(
                mmu,
                space,
                curr_ptr.wrapping_add(ts_bytes),
                timer.remaining_ns(now_ns),
                word,
                endian,
            )
            .is_err()
        {
            return EFAULT;
        }
        0
    }

    pub(crate) fn sys_signalfd4(
        &mut self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        endian: Endianness,
        args: &[u64; 6],
    ) -> i64 {
        let req_fd = args[0] as i32;
        let mask_ptr = args[1];
        let sizemask = args[2];
        let flags = args[3];
        if flags & !SFD_KNOWN_MASK != 0 || sizemask < 8 {
            return EINVAL;
        }
        if mask_ptr == 0 {
            return EFAULT;
        }
        let Ok(mask_raw) = mmu.read_int(Address::new(space, mask_ptr), 8, endian) else {
            return EFAULT;
        };
        let mask = mask_raw as u64;
        if req_fd != -1 {
            let Some(SpecialFd::Signal(st)) = self.special_fds.fds.get_mut(&req_fd) else {
                return if self.is_valid_fd(req_fd) {
                    EINVAL
                } else {
                    EBADF
                };
            };
            st.mask = mask;
            return i64::from(req_fd);
        }
        let Some(fd) = self.alloc_fd_number() else {
            return EMFILE;
        };
        let _prev = self.special_fds.fds.insert(
            fd,
            SpecialFd::Signal(SignalFdState {
                mask,
                pending: VecDeque::new(),
            }),
        );
        if flags & SFD_CLOEXEC != 0 {
            self.set_fd_cloexec(fd, true);
        }
        if flags & SFD_NONBLOCK != 0 {
            self.set_fd_nonblock(fd, true);
        }
        i64::from(fd)
    }

    pub(crate) fn sys_memfd_create(
        &mut self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        name_ptr: u64,
        flags: u64,
    ) -> i64 {
        if flags & !MFD_KNOWN_MASK != 0 {
            return EINVAL;
        }
        let _name = match crate::linux_user_fs::read_guest_path(mmu, space, name_ptr) {
            Ok(n) => n,
            Err(e) => return e,
        };
        let Some(fd) = self.alloc_fd_number() else {
            return EMFILE;
        };
        self.special_fds.next_memfd_id = self.special_fds.next_memfd_id.saturating_add(1).max(1);
        let id = self.special_fds.next_memfd_id;
        let backing = MemFdBacking {
            data: Arc::new(Vec::new()),
            seals: if flags & MFD_ALLOW_SEALING != 0 {
                0
            } else {
                F_SEAL_SEAL
            },
            allow_sealing: flags & MFD_ALLOW_SEALING != 0,
        };
        let _prev_b = self.special_fds.memfds.insert(id, backing);
        let _prev_f = self
            .special_fds
            .fds
            .insert(fd, SpecialFd::MemFd(MemFdHandle { id, pos: 0 }));
        if flags & MFD_CLOEXEC != 0 {
            self.set_fd_cloexec(fd, true);
        }
        i64::from(fd)
    }

    /// Handle `fcntl` `F_ADD_SEALS` (`1033`) / `F_GET_SEALS` (`1034`) for `memfd` descriptors.
    pub(crate) fn memfd_fcntl_seals(&mut self, fd: i32, add: bool, arg: u64) -> i64 {
        let Some(SpecialFd::MemFd(handle_ref)) = self.special_fds.fds.get(&fd) else {
            return EINVAL;
        };
        let handle = *handle_ref;
        let Some(backing) = self.special_fds.memfds.get_mut(&handle.id) else {
            return EBADF;
        };
        if !add {
            return i64::from(backing.seals);
        }
        let req = arg as u32;
        if req & !KNOWN_SEALS_MASK != 0 {
            return EINVAL;
        }
        if !backing.allow_sealing || (backing.seals & F_SEAL_SEAL) != 0 {
            return EPERM;
        }
        backing.seals |= req;
        0
    }

    /// Read from a special descriptor (`eventfd`, `timerfd`, `signalfd`, `memfd`).
    pub(crate) fn special_fd_read(
        &mut self,
        mmu: &mut SoftMmu,
        isa: &gndli_sleigh::IsaInfo,
        icount: u64,
        fd: i32,
        buf_addr: u64,
        count: u64,
    ) -> Option<i64> {
        let space = isa.default_space;
        let endian = isa.endian;
        let nonblock = self.is_fd_nonblock(fd);
        let now_ns = self.current_clock_ns(icount);
        let kind = self.special_fds.fds.get_mut(&fd)?;
        match kind {
            SpecialFd::Event(ev) => {
                if count < EVENTFD_WORD_BYTES as u64 {
                    return Some(EINVAL);
                }
                if ev.counter == 0 {
                    return Some(EAGAIN);
                }
                let val = if ev.semaphore {
                    ev.counter -= 1;
                    1
                } else {
                    let prev = ev.counter;
                    ev.counter = 0;
                    prev
                };
                if mmu
                    .write_int(
                        Address::new(space, buf_addr),
                        u128::from(val),
                        EVENTFD_WORD_BYTES,
                        endian,
                    )
                    .is_err()
                {
                    return Some(EFAULT);
                }
                Some(EVENTFD_WORD_BYTES as i64)
            }
            SpecialFd::Timer(timer) => {
                if count < EVENTFD_WORD_BYTES as u64 {
                    return Some(EINVAL);
                }
                let exp = timer.take_expirations(now_ns);
                if exp == 0 {
                    return Some(EAGAIN);
                }
                if mmu
                    .write_int(
                        Address::new(space, buf_addr),
                        u128::from(exp),
                        EVENTFD_WORD_BYTES,
                        endian,
                    )
                    .is_err()
                {
                    return Some(EFAULT);
                }
                Some(EVENTFD_WORD_BYTES as i64)
            }
            SpecialFd::Signal(sig) => {
                if count < SIGNALFD_SIGINFO_SIZE as u64 {
                    return Some(EINVAL);
                }
                let Some(rec) = sig.pending.pop_front() else {
                    let _nb = nonblock;
                    return Some(EAGAIN);
                };
                let mut raw = [0u8; SIGNALFD_SIGINFO_SIZE];
                let put32 = |dst: &mut [u8], v: u32| {
                    let b = match endian {
                        Endianness::Little => v.to_le_bytes(),
                        Endianness::Big => v.to_be_bytes(),
                    };
                    dst.copy_from_slice(&b);
                };
                put32(&mut raw[0..4], rec.signo);
                put32(&mut raw[12..16], rec.pid);
                put32(&mut raw[16..20], rec.uid);
                if mmu
                    .write_bytes(Address::new(space, buf_addr), &raw)
                    .is_err()
                {
                    return Some(EFAULT);
                }
                Some(SIGNALFD_SIGINFO_SIZE as i64)
            }
            SpecialFd::MemFd(handle) => {
                let id = handle.id;
                let pos = handle.pos;
                let Some(backing) = self.special_fds.memfds.get(&id) else {
                    return Some(EBADF);
                };
                let start = usize::try_from(pos).unwrap_or(usize::MAX);
                if start >= backing.data.len() {
                    return Some(0);
                }
                let take = usize::try_from(count)
                    .unwrap_or(usize::MAX)
                    .min(backing.data.len() - start);
                if mmu
                    .write_bytes(
                        Address::new(space, buf_addr),
                        &backing.data[start..start + take],
                    )
                    .is_err()
                {
                    return Some(EFAULT);
                }
                if let Some(SpecialFd::MemFd(h)) = self.special_fds.fds.get_mut(&fd) {
                    h.pos = h.pos.saturating_add(take as u64);
                }
                Some(take as i64)
            }
        }
    }

    /// Write to a special descriptor (`eventfd` or `memfd`).
    pub(crate) fn special_fd_write(
        &mut self,
        endian: Endianness,
        fd: i32,
        data: &[u8],
    ) -> Option<i64> {
        match self.special_fds.fds.get_mut(&fd)? {
            SpecialFd::Event(ev) => {
                if data.len() < EVENTFD_WORD_BYTES {
                    return Some(EINVAL);
                }
                let arr: [u8; 8] = [
                    data[0], data[1], data[2], data[3], data[4], data[5], data[6], data[7],
                ];
                let inc = match endian {
                    Endianness::Little => u64::from_le_bytes(arr),
                    Endianness::Big => u64::from_be_bytes(arr),
                };
                if inc == u64::MAX {
                    return Some(EINVAL);
                }
                let Some(sum) = ev.counter.checked_add(inc) else {
                    return Some(EAGAIN);
                };
                if sum == u64::MAX {
                    return Some(EAGAIN);
                }
                ev.counter = sum;
                Some(EVENTFD_WORD_BYTES as i64)
            }
            SpecialFd::Timer(_) | SpecialFd::Signal(_) => Some(EINVAL),
            SpecialFd::MemFd(handle) => {
                let id = handle.id;
                let pos = handle.pos;
                let Some(backing) = self.special_fds.memfds.get(&id) else {
                    return Some(EBADF);
                };
                if backing.seals & F_SEAL_WRITE != 0 {
                    return Some(EPERM);
                }
                let Ok(start) = usize::try_from(pos) else {
                    return Some(ENOSPC);
                };
                let Some(end) = start.checked_add(data.len()) else {
                    return Some(ENOSPC);
                };
                let old_len = backing.data.len();
                if end > old_len {
                    if backing.seals & F_SEAL_GROW != 0 {
                        return Some(EPERM);
                    }
                    let growth = end - old_len;
                    if let Err(err) = self.charge_vfs_quota(growth) {
                        return Some(err);
                    }
                }
                if let Some(backing) = self.special_fds.memfds.get_mut(&id) {
                    let buf = Arc::make_mut(&mut backing.data);
                    if buf.len() < end {
                        buf.resize(end, 0);
                    }
                    buf[start..end].copy_from_slice(data);
                }
                if let Some(SpecialFd::MemFd(h)) = self.special_fds.fds.get_mut(&fd) {
                    h.pos = end as u64;
                }
                Some(data.len() as i64)
            }
        }
    }

    /// Truncate a `memfd` descriptor (`ftruncate`).
    pub(crate) fn memfd_ftruncate(&mut self, fd: i32, new_len: u64) -> Option<i64> {
        let SpecialFd::MemFd(handle_ref) = self.special_fds.fds.get(&fd)? else {
            return None;
        };
        let handle = *handle_ref;
        let Ok(target) = usize::try_from(new_len) else {
            return Some(EINVAL);
        };
        let Some(backing) = self.special_fds.memfds.get(&handle.id) else {
            return Some(EBADF);
        };
        let old_len = backing.data.len();
        if target < old_len && (backing.seals & F_SEAL_SHRINK != 0) {
            return Some(EPERM);
        }
        if target > old_len && (backing.seals & F_SEAL_GROW != 0) {
            return Some(EPERM);
        }
        if target != old_len && (backing.seals & F_SEAL_WRITE != 0) {
            return Some(EPERM);
        }
        if target > old_len {
            if let Err(err) = self.charge_vfs_quota(target - old_len) {
                return Some(err);
            }
        } else if target < old_len {
            self.release_vfs_quota(old_len - target);
        }
        if let Some(backing) = self.special_fds.memfds.get_mut(&handle.id) {
            Arc::make_mut(&mut backing.data).resize(target, 0);
        }
        Some(0)
    }

    /// Seek on a `memfd` descriptor.
    pub(crate) fn memfd_lseek(&mut self, fd: i32, offset: i64, whence: u64) -> Option<i64> {
        let SpecialFd::MemFd(handle_ref) = self.special_fds.fds.get(&fd)? else {
            return None;
        };
        let handle = *handle_ref;
        let len = self
            .special_fds
            .memfds
            .get(&handle.id)
            .map_or(0, |b| b.data.len() as i64);
        let base = match whence {
            0 => 0i64,
            1 => handle.pos as i64,
            2 => len,
            _ => return Some(EINVAL),
        };
        match base.checked_add(offset) {
            Some(pos) if pos >= 0 => {
                if let Some(SpecialFd::MemFd(h)) = self.special_fds.fds.get_mut(&fd) {
                    h.pos = pos as u64;
                }
                Some(pos)
            }
            _ => Some(EINVAL),
        }
    }
}

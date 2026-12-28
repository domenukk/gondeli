//! Cooperative single-threaded user-mode thread scheduler, signal state, and virtual
//! `PROT_NONE` reservation tracker backing [`crate::linux_user::LinuxUserEnv`].
//!
//! 100% deterministic, `#![forbid(unsafe_code)]`, and `wasm32-unknown-unknown`-compatible.

use std::collections::{BTreeMap, VecDeque};

use gndli_core::{
    Address, AddressSpaceId, ArchId, Endianness, FastMap, FastSet, new_fast_map, new_fast_set,
};
use gndli_sleigh::IsaInfo;

use crate::error::EmuExit;
use crate::linux_abi_ext::{ExtLinuxAbi, encode_syscall_result};
use crate::linux_user::set_tls_pointer;
use crate::mem::SoftMmu;
use crate::state::CpuState;

/// `stack_t.ss_flags`: alternate signal stack is currently disabled.
pub(crate) const SS_DISABLE: i32 = 2;

/// Maximum `PROT_NONE` virtual address reservation length (`1 TiB`).
pub(crate) const MAX_PROT_NONE_RESERVATION: u64 = 1u64 << 40;

/// High 64-bit canonical user-space `mmap` cursor (avoids colliding with `DEFAULT_STACK_TOP`).
pub(crate) const HIGH_MMAP_BASE_64: u64 = 0x0000_7000_0000_0000;

/// Upper bound of 47-bit canonical user virtual address space (required by Go runtime).
pub(crate) const HIGH_MMAP_LIMIT_64: u64 = 0x0000_7fff_0000_0000;

pub(crate) const EAGAIN: i64 = -11;
const EFAULT: i64 = -14;
const EINVAL: i64 = -22;
const ENOSYS: i64 = -38;

const MAX_SYNC_TRACKED_ADDRS: usize = 4_096;

pub(crate) const CLONE_VM: u64 = 0x0000_0100;
pub(crate) const CLONE_THREAD: u64 = 0x0001_0000;
pub(crate) const CLONE_SETTLS: u64 = 0x0008_0000;
const CLONE_PARENT_SETTID: u64 = 0x0010_0000;
const CLONE_CHILD_CLEARTID: u64 = 0x0020_0000;
const CLONE_CHILD_SETTID: u64 = 0x0100_0000;

const FUTEX_WAIT: u64 = 0;
const FUTEX_WAKE: u64 = 1;
const FUTEX_WAIT_BITSET: u64 = 9;
const FUTEX_WAKE_BITSET: u64 = 10;
const FUTEX_CMD_MASK: u64 = 0x7f;

const SIG_BLOCK: u64 = 0;
const SIG_UNBLOCK: u64 = 1;
const SIG_SETMASK: u64 = 2;
const SIGKILL_STOP_MASK: u64 = (1u64 << (9 - 1)) | (1u64 << (19 - 1));

/// Saved `stack_t` (alternate signal stack) metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SigAltStack {
    pub sp: u64,
    pub flags: i32,
    pub size: u64,
}

impl Default for SigAltStack {
    fn default() -> Self {
        Self {
            sp: 0,
            flags: SS_DISABLE,
            size: 0,
        }
    }
}

/// Snapshot of one suspended cooperative guest thread.
#[derive(Clone, Debug)]
pub(crate) struct GuestThread {
    pub tid: u32,
    pub cpu: CpuState,
    pub clear_child_tid: u64,
    pub sigmask: u64,
    pub altstack: SigAltStack,
    pub woken_futex_addr: Option<u64>,
    pub joined_child_tid: Option<u32>,
}

/// Synchronization metadata delivered when switching onto a previously parked [`GuestThread`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SwitchSyncInfo {
    pub woken_futex_addr: Option<u64>,
    pub joined_child_tid: Option<u32>,
}

/// Outcome of a cooperative `futex` or yield dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CoopStep {
    /// Stay on the current thread and write `ret` as the syscall return value.
    Return(i64),
    /// Switched to another cooperative thread carrying optional HB sync edges.
    Switched(SwitchSyncInfo),
}

/// Partition of a `[start, end)` query into `(reserved_subranges, unreserved_subranges)`.
pub(crate) type RangeSplit = (Vec<(u64, u64)>, Vec<(u64, u64)>);

/// Disjoint, coalesced set of reserved (unmaterialized) `PROT_NONE` virtual intervals.
#[derive(Clone, Debug, Default)]
pub(crate) struct ReservationSet {
    /// Maps `start -> exclusive_end`.
    ranges: BTreeMap<u64, u64>,
}

impl ReservationSet {
    pub fn overlaps(&self, start: u64, end: u64) -> bool {
        if start >= end {
            return false;
        }
        if let Some((&_s, &e)) = self.ranges.range(..end).next_back()
            && e > start
        {
            return true;
        }
        false
    }

    pub fn insert(&mut self, mut start: u64, mut end: u64) {
        if start >= end {
            return;
        }
        let mut to_remove = Vec::new();
        for (&s, &e) in self.ranges.range(..=end) {
            if e >= start {
                start = start.min(s);
                end = end.max(e);
                to_remove.push(s);
            }
        }
        for s in to_remove {
            let _rem = self.ranges.remove(&s);
        }
        let _prev = self.ranges.insert(start, end);
    }

    /// Remove `[start, end)` from reserved intervals and return the `(reserved_parts, other_parts)`
    /// partition covering `[start, end)`.
    pub fn subtract(&mut self, start: u64, end: u64) -> RangeSplit {
        if start >= end {
            return (Vec::new(), Vec::new());
        }
        let mut reserved_hits = Vec::new();
        let mut to_remove = Vec::new();
        let mut to_add = Vec::new();
        for (&s, &e) in self.ranges.range(..end) {
            if e <= start {
                continue;
            }
            to_remove.push(s);
            let lo = s.max(start);
            let hi = e.min(end);
            reserved_hits.push((lo, hi));
            if s < start {
                to_add.push((s, start));
            }
            if e > end {
                to_add.push((end, e));
            }
        }
        for s in to_remove {
            let _rem = self.ranges.remove(&s);
        }
        for (s, e) in to_add {
            let _prev = self.ranges.insert(s, e);
        }
        let mut unreserved = Vec::new();
        let mut cur = start;
        for &(lo, hi) in &reserved_hits {
            if lo > cur {
                unreserved.push((cur, lo));
            }
            cur = hi;
        }
        if cur < end {
            unreserved.push((cur, end));
        }
        (reserved_hits, unreserved)
    }
}

/// Cooperative scheduler + signal table embedded inside [`crate::linux_user::LinuxUserEnv`].
#[derive(Clone, Debug)]
pub(crate) struct ThreadState {
    pub next_tid: u32,
    pub sigmask: u64,
    pub altstack: SigAltStack,
    pub sigactions: FastMap<u64, [u8; 32]>,
    pub sig_frames: Vec<CpuState>,
    pub runnable: VecDeque<GuestThread>,
    pub sleeping: VecDeque<GuestThread>,
    pub futex_waiters: FastMap<u64, VecDeque<GuestThread>>,
    pub exited_tid_addrs: FastMap<u64, u32>,
    pub woken_futex_addrs: FastSet<u64>,
}

impl Default for ThreadState {
    fn default() -> Self {
        Self {
            next_tid: 0,
            sigmask: 0,
            altstack: SigAltStack::default(),
            sigactions: new_fast_map(),
            sig_frames: Vec::new(),
            runnable: VecDeque::new(),
            sleeping: VecDeque::new(),
            futex_waiters: new_fast_map(),
            exited_tid_addrs: new_fast_map(),
            woken_futex_addrs: new_fast_set(),
        }
    }
}

impl ThreadState {
    pub fn new(initial_tid: u32) -> Self {
        Self {
            next_tid: initial_tid.saturating_add(1),
            ..Self::default()
        }
    }

    pub fn record_exited_tid_addr(&mut self, tid_addr: u64, child_tid: u32) {
        if self.exited_tid_addrs.len() >= MAX_SYNC_TRACKED_ADDRS {
            self.exited_tid_addrs.clear();
        }
        let _prev = self.exited_tid_addrs.insert(tid_addr, child_tid);
    }

    pub fn record_woken_futex_addr(&mut self, uaddr: u64) {
        if self.woken_futex_addrs.len() >= MAX_SYNC_TRACKED_ADDRS {
            self.woken_futex_addrs.clear();
        }
        let _ins = self.woken_futex_addrs.insert(uaddr);
    }

    pub fn wake_futex(&mut self, uaddr: u64, max_wake: usize) -> usize {
        self.wake_futex_with_join(uaddr, max_wake, None)
    }

    pub fn wake_futex_with_join(
        &mut self,
        uaddr: u64,
        max_wake: usize,
        joined_child_tid: Option<u32>,
    ) -> usize {
        if max_wake == 0 {
            return 0;
        }
        let mut woken = 0usize;
        let remove_key = if let Some(q) = self.futex_waiters.get_mut(&uaddr) {
            while woken < max_wake {
                let Some(mut thr) = q.pop_front() else {
                    break;
                };
                thr.woken_futex_addr = Some(uaddr);
                thr.joined_child_tid = joined_child_tid;
                self.runnable.push_back(thr);
                woken += 1;
            }
            q.is_empty()
        } else {
            false
        };
        if remove_key {
            let _rem = self.futex_waiters.remove(&uaddr);
        }
        woken
    }

    pub fn pop_next_runnable(&mut self) -> Option<GuestThread> {
        self.runnable
            .pop_front()
            .or_else(|| self.sleeping.pop_front())
    }

    pub fn switch_to(
        &mut self,
        cpu: &mut CpuState,
        cur_tid: &mut u32,
        cur_clear_tid: &mut u64,
        next: GuestThread,
    ) -> SwitchSyncInfo {
        let icount = cpu.icount;
        *cpu = next.cpu;
        cpu.icount = icount;
        cpu.sync_pc_to_reg();
        *cur_tid = next.tid;
        *cur_clear_tid = next.clear_child_tid;
        self.sigmask = next.sigmask;
        self.altstack = next.altstack;
        SwitchSyncInfo {
            woken_futex_addr: next.woken_futex_addr,
            joined_child_tid: next.joined_child_tid,
        }
    }

    pub fn capture_current(
        &self,
        cpu: &CpuState,
        isa: &IsaInfo,
        addr: Address,
        cur_tid: u32,
        cur_clear_tid: u64,
        ret_val: i64,
    ) -> Result<GuestThread, EmuExit> {
        let mut saved = cpu.clone();
        let next_pc = Address::new(
            addr.space,
            addr.offset.wrapping_add(syscall_insn_len(isa, cpu)),
        );
        saved.pc = next_pc;
        saved.sync_pc_to_reg();
        write_ret(&mut saved, isa, ret_val, addr)?;
        Ok(GuestThread {
            tid: cur_tid,
            cpu: saved,
            clear_child_tid: cur_clear_tid,
            sigmask: self.sigmask,
            altstack: self.altstack,
            woken_futex_addr: None,
            joined_child_tid: None,
        })
    }

    /// Spawn a cooperative user thread for `clone(CLONE_VM | CLONE_THREAD, ...)`.
    pub fn handle_clone(
        &mut self,
        cpu: &CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        addr: Address,
        args: &[u64; 6],
        set_sp: fn(&mut CpuState, &IsaInfo, u64) -> Result<(), EmuExit>,
    ) -> Result<i64, EmuExit> {
        let flags = args[0];
        let child_stack = args[1];
        let ptid = args[2];
        let generic_order = matches!(isa.arch, ArchId::X86_64)
            || ExtLinuxAbi::detect(isa) == Some(ExtLinuxAbi::LoongArch64);
        let (ctid, newtls) = if generic_order {
            (args[3], args[4])
        } else {
            // Linux `CONFIG_CLONE_BACKWARDS` (aarch64, riscv64, arm).
            (args[4], args[3])
        };
        if (flags & (CLONE_VM | CLONE_THREAD)) == 0 {
            return Ok(ENOSYS);
        }
        let child_tid = self.next_tid;
        self.next_tid = self.next_tid.saturating_add(1).max(1001);
        let space = isa.default_space;
        if (flags & CLONE_PARENT_SETTID) != 0 && ptid != 0 {
            let _ok = mmu.write_int(
                Address::new(space, ptid),
                u128::from(child_tid),
                4,
                isa.endian,
            );
        }
        if (flags & CLONE_CHILD_SETTID) != 0 && ctid != 0 {
            let _ok = mmu.write_int(
                Address::new(space, ctid),
                u128::from(child_tid),
                4,
                isa.endian,
            );
        }
        let mut child_cpu = cpu.clone();
        child_cpu.pc = Address::new(
            addr.space,
            addr.offset.wrapping_add(syscall_insn_len(isa, cpu)),
        );
        child_cpu.sync_pc_to_reg();
        if child_stack != 0 {
            set_sp(&mut child_cpu, isa, child_stack)?;
        }
        if (flags & CLONE_SETTLS) != 0 {
            set_tls_pointer(&mut child_cpu, isa, newtls);
        }
        write_ret(&mut child_cpu, isa, 0, addr)?;
        let clear_tid = if (flags & CLONE_CHILD_CLEARTID) != 0 {
            ctid
        } else {
            0
        };
        self.runnable.push_back(GuestThread {
            tid: child_tid,
            cpu: child_cpu,
            clear_child_tid: clear_tid,
            sigmask: self.sigmask,
            altstack: SigAltStack::default(),
            woken_futex_addr: None,
            joined_child_tid: None,
        });
        Ok(i64::from(child_tid))
    }

    /// Handle `futex(uaddr, op, val, timeout, ...)`.
    ///
    /// Returns [`CoopStep::Return`] to return directly to the current thread, or
    /// [`CoopStep::Switched`] when control switched to another cooperative thread.
    // HYGIENE: cooperative futex dispatch needs explicit caller thread state fields
    #[expect(clippy::too_many_arguments)]
    pub fn handle_futex(
        &mut self,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        addr: Address,
        args: &[u64; 6],
        cur_tid: &mut u32,
        cur_clear_tid: &mut u64,
    ) -> Result<CoopStep, EmuExit> {
        let uaddr = args[0];
        let cmd = args[1] & FUTEX_CMD_MASK;
        let val = args[2] as u32;
        match cmd {
            FUTEX_WAIT | FUTEX_WAIT_BITSET => {
                let Ok(cur) = mmu.read_int(Address::new(isa.default_space, uaddr), 4, isa.endian)
                else {
                    return Ok(CoopStep::Return(EFAULT));
                };
                if (cur as u32) != val {
                    return Ok(CoopStep::Return(EAGAIN));
                }
                if let Some(next) = self.pop_next_runnable() {
                    let saved =
                        self.capture_current(cpu, isa, addr, *cur_tid, *cur_clear_tid, 0)?;
                    self.futex_waiters
                        .entry(uaddr)
                        .or_default()
                        .push_back(saved);
                    let sync = self.switch_to(cpu, cur_tid, cur_clear_tid, next);
                    Ok(CoopStep::Switched(sync))
                } else {
                    // Single-thread fallback: do not deadlock forever; return 0.
                    Ok(CoopStep::Return(0))
                }
            }
            FUTEX_WAKE | FUTEX_WAKE_BITSET => {
                let count = (val as usize).min(1024);
                let woken = self.wake_futex(uaddr, count);
                Ok(CoopStep::Return(woken as i64))
            }
            _ => Ok(CoopStep::Return(0)),
        }
    }

    /// Return `true` when `op` is a `FUTEX_WAKE` or `FUTEX_WAKE_BITSET` release operation.
    #[inline]
    #[must_use]
    pub const fn is_futex_wake(op: u64) -> bool {
        let cmd = op & FUTEX_CMD_MASK;
        cmd == FUTEX_WAKE || cmd == FUTEX_WAKE_BITSET
    }

    /// Return `true` when `op` is a `FUTEX_WAIT` or `FUTEX_WAIT_BITSET` acquire operation.
    #[inline]
    #[must_use]
    pub const fn is_futex_wait(op: u64) -> bool {
        let cmd = op & FUTEX_CMD_MASK;
        cmd == FUTEX_WAIT || cmd == FUTEX_WAIT_BITSET
    }

    /// Yield the current thread to any other runnable thread (`to_sleep` lowers priority so
    /// polling background threads like Go `sysmon` never starve runnable work).
    pub fn yield_current(
        &mut self,
        cpu: &mut CpuState,
        isa: &IsaInfo,
        addr: Address,
        cur_tid: &mut u32,
        cur_clear_tid: &mut u64,
        to_sleep: bool,
    ) -> Result<CoopStep, EmuExit> {
        let Some(next) = self.runnable.pop_front() else {
            return Ok(CoopStep::Return(0));
        };
        let saved = self.capture_current(cpu, isa, addr, *cur_tid, *cur_clear_tid, 0)?;
        if to_sleep {
            self.sleeping.push_back(saved);
        } else {
            self.runnable.push_back(saved);
        }
        let sync = self.switch_to(cpu, cur_tid, cur_clear_tid, next);
        Ok(CoopStep::Switched(sync))
    }

    /// Handle `rt_sigaction(sig, act, oldact, sigsetsize)`.
    pub fn handle_rt_sigaction(
        &mut self,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        args: &[u64; 6],
    ) -> i64 {
        let sig = args[0];
        let act = args[1];
        let oldact = args[2];
        if sig == 0 || sig > 64 {
            return EINVAL;
        }
        let sz = if isa.addr_bits <= 32 {
            20usize
        } else {
            32usize
        };
        let space = isa.default_space;
        if oldact != 0 {
            let prev = self.sigactions.get(&sig).copied().unwrap_or([0u8; 32]);
            if mmu
                .write_bytes(Address::new(space, oldact), &prev[..sz])
                .is_err()
            {
                return EFAULT;
            }
        }
        if act != 0 {
            if sig == 9 || sig == 19 {
                return EINVAL;
            }
            let mut buf = [0u8; 32];
            if mmu
                .read_bytes(Address::new(space, act), &mut buf[..sz])
                .is_err()
            {
                return EFAULT;
            }
            let _prev = self.sigactions.insert(sig, buf);
        }
        0
    }

    /// Handle `rt_sigprocmask(how, set, oldset, sigsetsize)`.
    pub fn handle_rt_sigprocmask(
        &mut self,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        args: &[u64; 6],
    ) -> i64 {
        let how = args[0];
        let set = args[1];
        let oldset = args[2];
        let sz = (args[3] as usize).clamp(1, 8);
        let space = isa.default_space;
        if oldset != 0
            && mmu
                .write_int(
                    Address::new(space, oldset),
                    u128::from(self.sigmask),
                    sz,
                    isa.endian,
                )
                .is_err()
        {
            return EFAULT;
        }
        if set != 0 {
            let Ok(raw_mask) = mmu.read_int(Address::new(space, set), sz, isa.endian) else {
                return EFAULT;
            };
            let mask = raw_mask as u64;
            match how {
                SIG_BLOCK => self.sigmask |= mask,
                SIG_UNBLOCK => self.sigmask &= !mask,
                SIG_SETMASK => self.sigmask = mask,
                _ => return EINVAL,
            }
            self.sigmask &= !SIGKILL_STOP_MASK;
        }
        0
    }

    /// Handle `sigaltstack(ss, old_ss)`.
    pub fn handle_sigaltstack(&mut self, mmu: &mut SoftMmu, isa: &IsaInfo, args: &[u64; 6]) -> i64 {
        let ss = args[0];
        let old_ss = args[1];
        let space = isa.default_space;
        let is_32 = isa.addr_bits <= 32;
        if old_ss != 0 {
            let ok = if is_32 {
                mmu.write_int(
                    Address::new(space, old_ss),
                    u128::from(self.altstack.sp),
                    4,
                    isa.endian,
                )
                .and_then(|()| {
                    mmu.write_int(
                        Address::new(space, old_ss + 4),
                        u128::from(self.altstack.flags as u32),
                        4,
                        isa.endian,
                    )
                })
                .and_then(|()| {
                    mmu.write_int(
                        Address::new(space, old_ss + 8),
                        u128::from(self.altstack.size),
                        4,
                        isa.endian,
                    )
                })
            } else {
                mmu.write_int(
                    Address::new(space, old_ss),
                    u128::from(self.altstack.sp),
                    8,
                    isa.endian,
                )
                .and_then(|()| {
                    mmu.write_int(
                        Address::new(space, old_ss + 8),
                        u128::from(self.altstack.flags as u32),
                        4,
                        isa.endian,
                    )
                })
                .and_then(|()| mmu.write_int(Address::new(space, old_ss + 12), 0, 4, isa.endian))
                .and_then(|()| {
                    mmu.write_int(
                        Address::new(space, old_ss + 16),
                        u128::from(self.altstack.size),
                        8,
                        isa.endian,
                    )
                })
            };
            if ok.is_err() {
                return EFAULT;
            }
        }
        if ss != 0 {
            let parsed = if is_32 {
                mmu.read_int(Address::new(space, ss), 4, isa.endian)
                    .and_then(|sp| {
                        Ok((
                            sp as u64,
                            mmu.read_int(Address::new(space, ss + 4), 4, isa.endian)? as i32,
                        ))
                    })
                    .and_then(|(sp, fl)| {
                        Ok((
                            sp,
                            fl,
                            mmu.read_int(Address::new(space, ss + 8), 4, isa.endian)? as u64,
                        ))
                    })
            } else {
                mmu.read_int(Address::new(space, ss), 8, isa.endian)
                    .and_then(|sp| {
                        Ok((
                            sp as u64,
                            mmu.read_int(Address::new(space, ss + 8), 4, isa.endian)? as i32,
                        ))
                    })
                    .and_then(|(sp, fl)| {
                        Ok((
                            sp,
                            fl,
                            mmu.read_int(Address::new(space, ss + 16), 8, isa.endian)? as u64,
                        ))
                    })
            };
            match parsed {
                Ok((sp, flags, size)) => {
                    self.altstack = if (flags & SS_DISABLE) != 0 {
                        SigAltStack::default()
                    } else {
                        SigAltStack { sp, flags, size }
                    };
                }
                Err(_fault) => return EFAULT,
            }
        }
        0
    }

    /// Return the registered `sa_handler` word for `sig` (`0` = `SIG_DFL`, `1` = `SIG_IGN`).
    pub fn handler_addr(&self, sig: u64, ptr_size: usize, endian: Endianness) -> u64 {
        let Some(raw) = self.sigactions.get(&sig) else {
            return 0;
        };
        if ptr_size <= 4 {
            let b = [raw[0], raw[1], raw[2], raw[3]];
            u64::from(match endian {
                Endianness::Little => u32::from_le_bytes(b),
                Endianness::Big => u32::from_be_bytes(b),
            })
        } else {
            let b = [
                raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
            ];
            match endian {
                Endianness::Little => u64::from_le_bytes(b),
                Endianness::Big => u64::from_be_bytes(b),
            }
        }
    }
}

/// Handle `sched_getaffinity(pid, cpusetsize, mask)`: advertise a single online CPU (`0x01`).
pub(crate) fn handle_sched_getaffinity(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    cpusetsize: u64,
    mask_addr: u64,
    ptr_size: usize,
    endian: Endianness,
) -> i64 {
    let word = ptr_size.max(4) as u64;
    if cpusetsize < word || mask_addr == 0 {
        return EINVAL;
    }
    let n = word as usize;
    if mmu
        .write_int(Address::new(space, mask_addr), 1, n, endian)
        .is_err()
    {
        EFAULT
    } else {
        word as i64
    }
}

/// Return architecture-default `AT_HWCAP` flags (includes VFP + VFPv3 on ARM32).
pub(crate) const fn default_hwcap(arch: ArchId) -> u64 {
    match arch {
        // Linux ARM `HWCAP_VFP` (1 << 6) | `HWCAP_VFPv3` (1 << 13).
        ArchId::Arm | ArchId::Thumb => (1 << 6) | (1 << 13),
        _ => 0,
    }
}

pub(crate) fn syscall_insn_len(isa: &IsaInfo, cpu: &CpuState) -> u64 {
    match isa.arch {
        ArchId::X86 | ArchId::X86_64 | ArchId::Thumb => 2,
        ArchId::Arm => {
            if let Some(f) = isa.context_field("TMode")
                && cpu.context.get(f).is_ok_and(|v| v != 0)
            {
                2
            } else {
                4
            }
        }
        _ => 4,
    }
}

pub(crate) fn write_ret(
    cpu: &mut CpuState,
    isa: &IsaInfo,
    ret: i64,
    addr: Address,
) -> Result<(), EmuExit> {
    let names: &[&str] = match isa.arch {
        ArchId::X86_64 => &["RAX", "EAX"],
        ArchId::Aarch64 => &["x0", "X0"],
        ArchId::Arm | ArchId::Thumb => &["r0", "R0"],
        ArchId::Riscv64 | ArchId::Riscv32 => &["a0", "x10"],
        _ => {
            let Some(ext) = ExtLinuxAbi::detect(isa) else {
                return Err(EmuExit::HostTrap(format!(
                    "{addr}: unsupported syscall arch"
                )));
            };
            return write_ext_ret(cpu, isa, ext, ret, addr);
        }
    };
    for &n in names {
        if cpu.set_reg(isa, n, u128::from(ret as u64)).is_ok() {
            return Ok(());
        }
    }
    Err(EmuExit::HostTrap(format!(
        "{addr}: missing syscall return register"
    )))
}

/// Write a syscall result for an extra Linux ABI, applying its error-flag convention
/// (MIPS `a3`, PPC `cr0.SO`).
pub(crate) fn write_ext_ret(
    cpu: &mut CpuState,
    isa: &IsaInfo,
    ext: ExtLinuxAbi,
    ret: i64,
    addr: Address,
) -> Result<(), EmuExit> {
    let regs = ext.regs();
    let encoded = encode_syscall_result(ext.error_convention(), ret);
    let set_any = |cpu: &mut CpuState, names: &[&str], val: u64| -> Result<(), EmuExit> {
        if names
            .iter()
            .any(|n| cpu.set_reg(isa, n, u128::from(val)).is_ok())
        {
            Ok(())
        } else {
            Err(EmuExit::HostTrap(format!(
                "{addr}: missing {ext:?} syscall register {names:?}"
            )))
        }
    };
    set_any(cpu, regs.ret, encoded.value)?;
    if let (Some(names), Some(flag)) = (regs.err_flag, encoded.err_flag) {
        set_any(cpu, names, flag)?;
    }
    Ok(())
}

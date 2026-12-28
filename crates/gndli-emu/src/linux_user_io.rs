// SPDX-License-Identifier: MIT OR Apache-2.0
//! Stream, pipe, epoll, and process-lifecycle syscall handlers for [`LinuxUserEnv`].

use gndli_core::{Address, AddressSpaceId, Endianness};
use gndli_sleigh::IsaInfo;

use crate::error::EmuExit;
use crate::linux_abi_ext::ExtLinuxAbi;
use crate::linux_user::{EBADF, EFAULT, EINVAL, LinuxUserEnv, SysOp};
use crate::linux_user_fs::{MAP_ANONYMOUS_GENERIC, normalize_mmap_flags};
use crate::linux_user_proc::{
    ProcContext, build_fork_child, echild, finish_resumed_syscall, write_wait_status,
};
use crate::linux_user_stack::{align_up, set_opt_reg};
use crate::linux_user_threads::CLONE_SETTLS;
use crate::mem::{PAGE_SIZE, PagePerm, SoftMmu};
use crate::state::CpuState;
use crate::vmi::VmiEvent;

const MAX_IO_CHUNK: usize = 16 * 1024 * 1024;
const ENOSYS: i64 = -38;
/// Width of one i386 `old_mmap` argument-block word.
const OLD_MMAP_WORD: usize = 4;
/// Width of one `struct user_desc` word.
const USER_DESC_WORD: usize = 4;
/// Offset of `user_desc.base_addr`.
const USER_DESC_BASE_OFF: u64 = 4;
/// i386 `set_thread_area` first TLS GDT slot (`GDT_ENTRY_TLS_MIN`).
const I386_GDT_ENTRY_TLS_MIN: u64 = 6;
/// i386 last TLS GDT slot (`GDT_ENTRY_TLS_MAX`).
const I386_GDT_ENTRY_TLS_MAX: u64 = 8;
/// `user_desc.entry_number` value requesting automatic slot allocation.
const USER_DESC_ENTRY_AUTO: u64 = 0xffff_ffff;
/// Offset of the `user_desc` flag bitfield word.
const USER_DESC_FLAGS_OFF: u64 = 12;
/// `user_desc.seg_not_present` flag bit (clears the TLS descriptor).
const USER_DESC_SEG_NOT_PRESENT: u64 = 1 << 5;
/// Largest single `brk` growth step honoured.
const MAX_BRK_STEP: u64 = 256 * 1024 * 1024;
/// MIPS O32 `RLIM_INFINITY` (`0x7fffffff`, unlike the all-ones value of other ABIs).
const MIPS_O32_RLIM_INFINITY: u64 = 0x7fff_ffff;
/// MIPS second return register carrying the write end of `pipe`.
const MIPS_PIPE_SECOND_REG: &str = "v1";
const MAX_WRITEV_TOTAL: usize = 16 * 1024 * 1024;

impl LinuxUserEnv {
    pub(crate) fn snapshot_proc(&self, cpu: &CpuState, mmu: &mut SoftMmu) -> ProcContext {
        ProcContext {
            pid: self.pid,
            ppid: self.ppid,
            tid: self.tid,
            tid_address: self.tid_address,
            robust_list: self.robust_list,
            brk_base: self.brk_base,
            brk_cur: self.brk_cur,
            mmap_next: self.mmap_next,
            mmap_high_next: self.mmap_high_next,
            reserved: self.reserved.clone(),
            threads: self.threads.clone(),
            cpu: cpu.clone(),
            mem: mmu.snapshot(),
            pipe_ends: self.procs.pipe_ends.clone(),
        }
    }

    pub(crate) fn restore_proc(&mut self, ctx: ProcContext, cpu: &mut CpuState, mmu: &mut SoftMmu) {
        let icount = cpu.icount;
        let space = cpu.pc.space;
        self.pid = ctx.pid;
        self.ppid = ctx.ppid;
        self.tid = ctx.tid;
        self.tid_address = ctx.tid_address;
        self.robust_list = ctx.robust_list;
        self.brk_base = ctx.brk_base;
        self.brk_cur = ctx.brk_cur;
        self.mmap_next = ctx.mmap_next;
        self.mmap_high_next = ctx.mmap_high_next;
        self.reserved = ctx.reserved;
        self.threads = ctx.threads;
        self.procs.pipe_ends = ctx.pipe_ends;
        *cpu = ctx.cpu;
        cpu.icount = icount;
        cpu.sync_pc_to_reg();
        mmu.restore(&ctx.mem);
        mmu.record_code_space_invalidation(space);
    }

    pub(crate) fn finish_proc_exit(
        &mut self,
        code: i32,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
    ) -> Result<Option<i32>, EmuExit> {
        let exited_pid = self.pid;
        let exited_ppid = self.ppid;
        if let Some(bus) = &self.vmi {
            bus.publish(&VmiEvent::ProcessExit {
                pid: exited_pid,
                code,
            });
        }
        let Some((parent, wait)) = self.procs.waiters.pop() else {
            self.exit_code = Some(code);
            return Ok(Some(code));
        };
        let _z = self.procs.zombies.insert(exited_pid, (exited_ppid, code));
        self.restore_proc(parent, cpu, mmu);
        if let Some(zpid) = self.procs.find_zombie(self.pid, wait.target_pid)
            && let Some((_, zcode)) = self.procs.zombies.remove(&zpid)
        {
            let ret = match write_wait_status(mmu, isa.default_space, isa, wait.wstatus_addr, zcode)
            {
                Ok(()) => i64::from(zpid),
                Err(e) => e,
            };
            finish_resumed_syscall(cpu, isa, wait.wait_addr, ret)?;
            return Ok(None);
        }
        finish_resumed_syscall(cpu, isa, wait.wait_addr, echild())?;
        Ok(None)
    }

    pub(crate) fn handle_fork_proc(
        &mut self,
        cpu: &CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        addr: Address,
    ) -> Result<i64, EmuExit> {
        let cpid = self.procs.alloc_child_pid();
        let mut snap = self.snapshot_proc(cpu, mmu);
        snap.pid = cpid;
        snap.ppid = self.pid;
        snap.tid = cpid;
        let child = build_fork_child(snap, isa, addr)?;
        self.procs.on_fork();
        let _ins = self.procs.children.insert(cpid, child);
        Ok(i64::from(cpid))
    }

    pub(crate) fn handle_write(
        &mut self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        fd: i32,
        buf_addr: u64,
        raw_count: u64,
    ) -> i64 {
        let is_guest_file = self.fs.files.contains_key(&fd);
        if fd != 1 && fd != 2 && !is_guest_file && !self.procs.has_write_pipe(fd) {
            return EBADF;
        }
        let count = (raw_count as usize).min(MAX_IO_CHUNK);
        let mut data = vec![0u8; count];
        if mmu
            .read_bytes(Address::new(space, buf_addr), &mut data)
            .is_err()
        {
            return EFAULT;
        }
        if is_guest_file {
            return self.guest_file_write(fd, &data).unwrap_or(EBADF);
        }
        match fd {
            1 => {
                self.stdout.extend_from_slice(&data);
                self.stdio.emit(fd, &data);
                count as i64
            }
            2 => {
                self.stderr.extend_from_slice(&data);
                self.stdio.emit(fd, &data);
                count as i64
            }
            _ => self.procs.write_pipe(fd, &data).map_or(EBADF, |n| n as i64),
        }
    }

    // HYGIENE: mirrors Linux writev(fd, iov, iovcnt) ABI with target width and endianness
    #[expect(clippy::too_many_arguments)]
    pub(crate) fn handle_writev(
        &mut self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        ptr_size: usize,
        endian: Endianness,
        fd: i32,
        iov_addr: u64,
        raw_iovcnt: u64,
    ) -> i64 {
        let is_pipe = self.procs.has_write_pipe(fd);
        let is_guest_file = self.fs.files.contains_key(&fd);
        if fd != 1 && fd != 2 && !is_pipe && !is_guest_file {
            return EBADF;
        }
        let signed_cnt = if ptr_size <= 4 {
            i64::from(raw_iovcnt as i32)
        } else {
            raw_iovcnt as i64
        };
        if !(0..=1024).contains(&signed_cnt) {
            return EINVAL;
        }
        let iovcnt = signed_cnt as u64;
        let mut total = 0usize;
        let mut faulted = false;
        let entry_size = (ptr_size * 2) as u64;
        for i in 0..iovcnt {
            let Some(base_off) = i
                .checked_mul(entry_size)
                .and_then(|d| iov_addr.checked_add(d))
            else {
                faulted = true;
                break;
            };
            let Some(len_off) = base_off.checked_add(ptr_size as u64) else {
                faulted = true;
                break;
            };
            let Ok(ptr) = mmu.read_int(Address::new(space, base_off), ptr_size, endian) else {
                faulted = true;
                break;
            };
            let Ok(len) = mmu.read_int(Address::new(space, len_off), ptr_size, endian) else {
                faulted = true;
                break;
            };
            let avail = MAX_WRITEV_TOTAL.saturating_sub(total);
            let n = (len as usize).min(avail);
            if n == 0 {
                continue;
            }
            let mut data = vec![0u8; n];
            if mmu
                .read_bytes(Address::new(space, ptr as u64), &mut data)
                .is_err()
            {
                faulted = true;
                break;
            }
            if is_guest_file {
                match self.guest_file_write(fd, &data) {
                    Some(written) if written >= 0 => {
                        total += written as usize;
                        continue;
                    }
                    Some(err) if total == 0 => return err,
                    _ => return total as i64,
                }
            } else if fd == 1 {
                self.stdout.extend_from_slice(&data);
                self.stdio.emit(fd, &data);
            } else if fd == 2 {
                self.stderr.extend_from_slice(&data);
                self.stdio.emit(fd, &data);
            } else if let Some(written) = self.procs.write_pipe(fd, &data) {
                total += written;
                continue;
            } else {
                return if total == 0 { EBADF } else { total as i64 };
            }
            total += n;
        }
        if faulted && total == 0 {
            EFAULT
        } else {
            total as i64
        }
    }

    pub(crate) fn handle_read(
        &mut self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        fd: i32,
        buf_addr: u64,
        raw_count: u64,
    ) -> i64 {
        let count = (raw_count as usize).min(MAX_IO_CHUNK);
        if let Some(ret) = self.guest_file_read(mmu, space, fd, buf_addr, raw_count) {
            return ret;
        }
        if fd != 0 {
            let Some(chunk) = self.procs.peek_pipe(fd, count) else {
                return EBADF;
            };
            if chunk.is_empty() {
                0
            } else if mmu
                .write_bytes(Address::new(space, buf_addr), &chunk)
                .is_ok()
            {
                self.procs.consume_pipe(fd, chunk.len());
                chunk.len() as i64
            } else {
                EFAULT
            }
        } else {
            let avail = self.stdin.len().saturating_sub(self.stdin_pos);
            let take = count.min(avail);
            if take > 0 {
                let slice = &self.stdin[self.stdin_pos..self.stdin_pos + take];
                if mmu
                    .write_bytes(Address::new(space, buf_addr), slice)
                    .is_err()
                {
                    EFAULT
                } else {
                    self.stdin_pos += take;
                    take as i64
                }
            } else {
                let live = self.stdio.pull_stdin(count);
                if live.is_empty() {
                    0
                } else if mmu
                    .write_bytes(Address::new(space, buf_addr), &live)
                    .is_err()
                {
                    EFAULT
                } else {
                    live.len() as i64
                }
            }
        }
    }

    /// Dispatch `mmap`, `mmap2`, and i386 `old_mmap` (pointer to a six-word argument block),
    /// routing file-backed mappings of guest descriptors to the guest filesystem.
    pub(crate) fn dispatch_mmap(
        &mut self,
        op: SysOp,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        args: &[u64; 6],
    ) -> i64 {
        let space = isa.default_space;
        let mut a = *args;
        if matches!(op, SysOp::OldMmap) {
            for (i, slot) in a.iter_mut().enumerate() {
                let at = args[0].wrapping_add(i as u64 * OLD_MMAP_WORD as u64);
                match mmu.read_int(Address::new(space, at), OLD_MMAP_WORD, isa.endian) {
                    Ok(v) => *slot = v as u64,
                    Err(_fault) => return EFAULT,
                }
            }
        }
        let flags = normalize_mmap_flags(isa, a[3]);
        if flags & MAP_ANONYMOUS_GENERIC == 0
            && let Some(ret) = self.guest_file_mmap(mmu, isa, &a, flags, matches!(op, SysOp::Mmap2))
        {
            return ret;
        }
        crate::linux_user_helpers::handle_mmap(
            mmu,
            space,
            isa.addr_bits,
            a[0],
            a[1],
            a[2],
            flags,
            a[4],
            a[5],
            &mut self.mmap_next,
            &mut self.mmap_high_next,
            &mut self.reserved,
        )
    }

    /// Handle i386 `set_thread_area(struct user_desc *)`: install the TLS base in `GS`.
    ///
    /// Only the GDT TLS slots (`entry_number` `-1` or `6..=8`) are accepted. MIPS
    /// `set_thread_area` fails closed with `ENOSYS`: its `UserLocal` register (read through
    /// `rdhwr $29`) is not modelled by the interpreter.
    pub(crate) fn handle_set_thread_area(
        &mut self,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        desc_addr: u64,
    ) -> i64 {
        if ExtLinuxAbi::detect(isa) != Some(ExtLinuxAbi::I386) {
            return ENOSYS;
        }
        let space = isa.default_space;
        let entry_addr = Address::new(space, desc_addr);
        let base_addr = Address::new(space, desc_addr.wrapping_add(USER_DESC_BASE_OFF));
        let flags_addr = Address::new(space, desc_addr.wrapping_add(USER_DESC_FLAGS_OFF));
        let (Ok(entry), Ok(base), Ok(flags)) = (
            mmu.read_int(entry_addr, USER_DESC_WORD, isa.endian),
            mmu.read_int(base_addr, USER_DESC_WORD, isa.endian),
            mmu.read_int(flags_addr, USER_DESC_WORD, isa.endian),
        ) else {
            return EFAULT;
        };
        let entry = entry as u64;
        if entry == USER_DESC_ENTRY_AUTO {
            if mmu
                .write_int(
                    entry_addr,
                    u128::from(I386_GDT_ENTRY_TLS_MIN),
                    USER_DESC_WORD,
                    isa.endian,
                )
                .is_err()
            {
                return EFAULT;
            }
        } else if !(I386_GDT_ENTRY_TLS_MIN..=I386_GDT_ENTRY_TLS_MAX).contains(&entry) {
            return EINVAL;
        }
        // A not-present descriptor clears the TLS slot.
        let tls_base = if (flags as u64) & USER_DESC_SEG_NOT_PRESENT != 0 {
            0
        } else {
            base as u64
        };
        cpu.seg_bases.gs_base = tls_base;
        set_opt_reg(cpu, isa, "GS_OFFSET", tls_base);
        0
    }

    /// Handle `brk(req)`: grows only into unmapped, unreserved pages (never over an image,
    /// interpreter, or fixed mapping) and unmaps pages released by a shrink.
    pub(crate) fn handle_brk(&mut self, mmu: &mut SoftMmu, space: AddressSpaceId, req: u64) -> i64 {
        if req == 0 || req < self.brk_base {
            return self.brk_cur as i64;
        }
        let new_brk = align_up(req, PAGE_SIZE as u64);
        if new_brk <= self.brk_cur {
            let released = self.brk_cur - new_brk;
            if released > 0
                && mmu
                    .unmap_range(Address::new(space, new_brk), released)
                    .is_err()
            {
                return self.brk_cur as i64;
            }
            self.brk_cur = new_brk;
            return req as i64;
        }
        let delta = new_brk - self.brk_cur;
        if delta > MAX_BRK_STEP
            || self.reserved.overlaps(self.brk_cur, new_brk)
            || mmu.has_any_mapped_in_range(space, self.brk_cur, new_brk)
            || mmu
                .map_range(
                    Address::new(space, self.brk_cur),
                    delta,
                    PagePerm::RW | PagePerm::INIT,
                )
                .is_err()
        {
            return self.brk_cur as i64;
        }
        self.brk_cur = new_brk;
        req as i64
    }

    /// MIPS `pipe()`: return the read end in `v0` and the write end in `v1`.
    pub(crate) fn handle_pipe_in_regs(
        &mut self,
        cpu: &mut CpuState,
        isa: &IsaInfo,
        addr: Address,
    ) -> Result<i64, EmuExit> {
        let rfd = self.next_fd;
        let wfd = rfd.saturating_add(1);
        cpu.set_reg(isa, MIPS_PIPE_SECOND_REG, u128::from(wfd as u32))
            .map_err(|e| EmuExit::HostTrap(format!("{addr}: MIPS pipe: {e}")))?;
        self.next_fd = wfd.saturating_add(1);
        let _r = self.pipe_fds.insert(rfd);
        let _w = self.pipe_fds.insert(wfd);
        self.procs.alloc_pipe(rfd, wfd);
        Ok(i64::from(rfd))
    }

    pub(crate) fn handle_pipe(
        &mut self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        endian: Endianness,
        out_ptr: u64,
    ) -> i64 {
        let Some(_second_end) = out_ptr.checked_add(8) else {
            return EFAULT;
        };
        let rfd = self.next_fd;
        let wfd = rfd.saturating_add(1);
        let mut raw = [0u8; 8];
        let (b0, b1) = match endian {
            Endianness::Little => ((rfd as u32).to_le_bytes(), (wfd as u32).to_le_bytes()),
            Endianness::Big => ((rfd as u32).to_be_bytes(), (wfd as u32).to_be_bytes()),
        };
        raw[0..4].copy_from_slice(&b0);
        raw[4..8].copy_from_slice(&b1);
        let dst = Address::new(space, out_ptr);
        let undo = mmu.capture_undo(dst, 8);
        if mmu.write_bytes(dst, &raw).is_ok() {
            self.next_fd = wfd.saturating_add(1);
            let _r = self.pipe_fds.insert(rfd);
            let _w = self.pipe_fds.insert(wfd);
            self.procs.alloc_pipe(rfd, wfd);
            0
        } else {
            mmu.restore_undo(&undo);
            EFAULT
        }
    }
}

/// Translate `clone(CLONE_SETTLS)` TLS arguments into the TLS base expected by the shared
/// thread core: i386 passes a `struct user_desc *` (its `base_addr` becomes the `GS` base);
/// MIPS TLS (`UserLocal`, read via `rdhwr $29`) is not modelled, so it fails closed.
pub(crate) fn clone_tls_args(
    mmu: &mut SoftMmu,
    isa: &IsaInfo,
    args: &[u64; 6],
) -> Result<[u64; 6], i64> {
    if args[0] & CLONE_SETTLS == 0 {
        return Ok(*args);
    }
    let mut out = *args;
    match ExtLinuxAbi::detect(isa) {
        Some(ExtLinuxAbi::I386) => {
            // Like the kernel's `copy_thread` → `do_set_thread_area(.., can_allocate = 0)`:
            // the descriptor must name an existing TLS slot; not-present clears the base.
            let desc = args[CLONE_BACKWARDS_TLS_ARG];
            let word = |mmu: &mut SoftMmu, off: u64| -> Result<u64, i64> {
                let at = Address::new(isa.default_space, desc.wrapping_add(off));
                mmu.read_int(at, USER_DESC_WORD, isa.endian)
                    .map(|v| v as u64)
                    .map_err(|_fault| EFAULT)
            };
            let entry = word(mmu, 0)?;
            let base = word(mmu, USER_DESC_BASE_OFF)?;
            let flags = word(mmu, USER_DESC_FLAGS_OFF)?;
            if !(I386_GDT_ENTRY_TLS_MIN..=I386_GDT_ENTRY_TLS_MAX).contains(&entry) {
                return Err(EINVAL);
            }
            out[CLONE_BACKWARDS_TLS_ARG] = if flags & USER_DESC_SEG_NOT_PRESENT != 0 {
                0
            } else {
                base
            };
            Ok(out)
        }
        Some(ExtLinuxAbi::MipsO32 | ExtLinuxAbi::MipsN64) => Err(ENOSYS),
        _ => Ok(out),
    }
}

/// `RLIM_INFINITY` for the ISA's `struct rlimit` word width.
pub(crate) fn rlim_infinity(isa: &IsaInfo, ext: Option<ExtLinuxAbi>) -> u64 {
    if ext == Some(ExtLinuxAbi::MipsO32) {
        MIPS_O32_RLIM_INFINITY
    } else if isa.addr_bits <= 32 {
        u64::from(u32::MAX)
    } else {
        u64::MAX
    }
}

/// Argument index of the TLS value for `CLONE_BACKWARDS` ABIs (i386, MIPS, PPC, ARM).
const CLONE_BACKWARDS_TLS_ARG: usize = 3;

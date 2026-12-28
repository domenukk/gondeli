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
use crate::linux_user_stack::set_opt_reg;
use crate::mem::SoftMmu;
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
const I386_GDT_ENTRY_TLS_MIN: u64 = 12;
/// `user_desc.entry_number` value requesting automatic slot allocation.
const USER_DESC_ENTRY_AUTO: u64 = 0xffff_ffff;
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
        let (Ok(entry), Ok(base)) = (
            mmu.read_int(entry_addr, USER_DESC_WORD, isa.endian),
            mmu.read_int(base_addr, USER_DESC_WORD, isa.endian),
        ) else {
            return EFAULT;
        };
        if entry as u64 == USER_DESC_ENTRY_AUTO
            && mmu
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
        cpu.seg_bases.gs_base = base as u64;
        set_opt_reg(cpu, isa, "GS_OFFSET", base as u64);
        0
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

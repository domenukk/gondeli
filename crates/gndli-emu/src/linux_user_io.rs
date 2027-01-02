// SPDX-License-Identifier: MIT OR Apache-2.0
//! Stream, pipe, socket I/O, `brk`/`mmap`, and cooperative process-lifecycle handlers for
//! [`LinuxUserEnv`].

use gndli_core::{Address, AddressSpaceId, Endianness};
use gndli_sleigh::IsaInfo;

use crate::error::EmuExit;
use crate::linux_abi_ext::ExtLinuxAbi;
use crate::linux_user::{EBADF, EFAULT, EINVAL, LinuxUserEnv};
use crate::linux_user_fd::StdioStream;
use crate::linux_user_fs::{MAP_ANONYMOUS_GENERIC, normalize_mmap_flags};
use crate::linux_user_net::{NetStep, SockRecvReq, SocketRecvResult};
use crate::linux_user_proc::{
    ProcContext, build_fork_child, echild, finish_resumed_syscall, write_wait_status,
};
use crate::linux_user_stack::{align_up_checked, set_opt_reg};
use crate::linux_user_syscalls::SysOp;
use crate::linux_user_threads::{CLONE_SETTLS, EAGAIN};
use crate::mem::{PAGE_SIZE, PagePerm, SoftMmu};
use crate::state::CpuState;
use crate::vmi::VmiEvent;

const MAX_IO_CHUNK: usize = 16 * 1024 * 1024;
const ENOSYS: i64 = -38;
const EMFILE: i64 = -24;
const ENOMEM: i64 = -12;
const O_NONBLOCK_FLAG: u64 = 0x800;
const O_CLOEXEC_FLAG: u64 = 0x8_0000;
const OLD_MMAP_WORD: usize = 4;
const USER_DESC_WORD: usize = 4;
const USER_DESC_BASE_OFF: u64 = 4;
const I386_GDT_ENTRY_TLS_MIN: u64 = 6;
const I386_GDT_ENTRY_TLS_MAX: u64 = 8;
const USER_DESC_ENTRY_AUTO: u64 = 0xffff_ffff;
const USER_DESC_FLAGS_OFF: u64 = 12;
const USER_DESC_SEG_NOT_PRESENT: u64 = 1 << 5;
const MAX_BRK_STEP: u64 = 256 * 1024 * 1024;
const MIPS_O32_RLIM_INFINITY: u64 = 0x7fff_ffff;
const MIPS_PIPE_SECOND_REG: &str = "v1";
const MAX_WRITEV_TOTAL: usize = 16 * 1024 * 1024;
const CLONE_BACKWARDS_TLS_ARG: usize = 3;

/// Result of a potentially blocking read/write syscall.
pub(crate) enum IoStep {
    Return(i64),
    Switched,
}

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
            files: self.fs.files.clone(),
            stdio_open: self.stdio_open,
            stdio_aliases: self.stdio_aliases.clone(),
            fd_cloexec: self.fd_cloexec.clone(),
            fd_nonblock: self.fd_nonblock.clone(),
            cwd: self.cwd.clone(),
            epolls: self.net.epolls.clone(),
            special_fds: self.special_fds.fds.clone(),
            shared_maps: self.shared_maps.clone(),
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
        self.fs.files = ctx.files;
        self.stdio_open = ctx.stdio_open;
        self.stdio_aliases = ctx.stdio_aliases;
        self.fd_cloexec = ctx.fd_cloexec;
        self.fd_nonblock = ctx.fd_nonblock;
        self.cwd = ctx.cwd;
        self.net.epolls = ctx.epolls;
        self.special_fds.fds = ctx.special_fds;
        self.shared_maps = ctx.shared_maps;
        *cpu = ctx.cpu;
        cpu.icount = icount;
        cpu.sync_pc_to_reg();
        mmu.restore(&ctx.mem);
        mmu.record_code_space_invalidation(space);
    }

    /// Cooperatively yield to another runnable child/blocked process when the current process
    /// blocks on a pipe, socket, poll, or accept. Keeps PC at `insn_addr` so the syscall retries
    /// when this process is resumed.
    pub(crate) fn try_coop_yield_blocked(
        &mut self,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        insn_addr: Address,
    ) -> Result<bool, EmuExit> {
        if let Some(next_proc) = self.procs.pop_next_runnable_proc() {
            let mut cur = self.snapshot_proc(cpu, mmu);
            cur.cpu.pc = insn_addr;
            cur.cpu.sync_pc_to_reg();
            self.procs.blocked_procs.push_back(cur);
            self.restore_proc(next_proc, cpu, mmu);
            return Ok(true);
        }
        // Fallback: if another cooperative thread within the same process is runnable, switch.
        if !self.threads.runnable.is_empty()
            && let Some(next_thread) = self.threads.pop_next_runnable()
        {
            let mut cur_cpu = cpu.clone();
            cur_cpu.pc = insn_addr;
            cur_cpu.sync_pc_to_reg();
            self.threads
                .runnable
                .push_back(crate::linux_user_threads::GuestThread {
                    tid: self.tid,
                    cpu: cur_cpu,
                    clear_child_tid: self.tid_address,
                    sigmask: self.threads.sigmask,
                    altstack: self.threads.altstack,
                    woken_futex_addr: None,
                    joined_child_tid: None,
                });
            let sync =
                self.threads
                    .switch_to(cpu, &mut self.tid, &mut self.tid_address, next_thread);
            self.sync_tsan_on_switch(sync);
            let _isa = isa;
            return Ok(true);
        }
        Ok(false)
    }

    pub(crate) fn finish_proc_exit(
        &mut self,
        code: i32,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
    ) -> Result<Option<i32>, EmuExit> {
        self.flush_all_shared_mappings(mmu);
        self.close_all_fds_for_exit();
        let exited_pid = self.pid;
        let exited_ppid = self.ppid;
        if let Some(bus) = &self.vmi {
            bus.publish(&VmiEvent::ProcessExit {
                pid: exited_pid,
                code,
            });
        }
        let _z = self.procs.zombies.insert(exited_pid, (exited_ppid, code));
        if let Some((parent, wait)) = self.procs.waiters.pop() {
            self.restore_proc(parent, cpu, mmu);
            if let Some(zpid) = self.procs.find_zombie(self.pid, wait.target_pid)
                && let Some((_, zcode)) = self.procs.zombies.remove(&zpid)
            {
                let ret = match write_wait_status(
                    mmu,
                    isa.default_space,
                    isa,
                    wait.wstatus_addr,
                    zcode,
                ) {
                    Ok(()) => i64::from(zpid),
                    Err(e) => e,
                };
                finish_resumed_syscall(cpu, isa, wait.wait_addr, ret)?;
                return Ok(None);
            }
            finish_resumed_syscall(cpu, isa, wait.wait_addr, echild())?;
            return Ok(None);
        }
        if let Some(next_proc) = self.procs.pop_next_runnable_proc() {
            self.restore_proc(next_proc, cpu, mmu);
            return Ok(None);
        }
        self.exit_code = Some(code);
        Ok(Some(code))
    }

    pub(crate) fn handle_fork_proc(
        &mut self,
        cpu: &CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        addr: Address,
    ) -> Result<i64, EmuExit> {
        if self.procs.total_procs_spawned >= self.limits.max_procs {
            return Ok(EAGAIN);
        }
        let cpid = self.procs.alloc_child_pid();
        let mut snap = self.snapshot_proc(cpu, mmu);
        snap.pid = cpid;
        snap.ppid = self.pid;
        snap.tid = cpid;
        let child = build_fork_child(snap, isa, addr)?;
        self.procs.on_fork();
        self.procs.total_procs_spawned = self.procs.total_procs_spawned.saturating_add(1);
        let _ins = self.procs.children.insert(cpid, child);
        Ok(i64::from(cpid))
    }

    pub(crate) fn write_to_stdout_checked(&mut self, data: &[u8]) -> Result<i64, EmuExit> {
        self.write_to_stdio_stream(StdioStream::Stdout, data)
    }

    pub(crate) fn write_to_stdio_stream(
        &mut self,
        stream: StdioStream,
        data: &[u8],
    ) -> Result<i64, EmuExit> {
        let fd_num = match stream {
            StdioStream::Stdin => return Ok(EBADF),
            StdioStream::Stdout => 1,
            StdioStream::Stderr => 2,
        };
        let cap = self.limits.max_output_bytes;
        let rem = cap.saturating_sub(self.total_output_bytes);
        if data.len() > rem {
            if rem > 0 {
                let prefix = &data[..rem];
                match stream {
                    StdioStream::Stdout => self.stdout.extend_from_slice(prefix),
                    StdioStream::Stderr => self.stderr.extend_from_slice(prefix),
                    StdioStream::Stdin => {}
                }
                self.stdio.emit(fd_num, prefix);
                self.total_output_bytes = cap;
            }
            return Err(EmuExit::HostTrap(format!(
                "output limit exceeded ({cap} bytes)"
            )));
        }
        match stream {
            StdioStream::Stdout => self.stdout.extend_from_slice(data),
            StdioStream::Stderr => self.stderr.extend_from_slice(data),
            StdioStream::Stdin => {}
        }
        self.stdio.emit(fd_num, data);
        self.total_output_bytes = self.total_output_bytes.saturating_add(data.len());
        Ok(data.len() as i64)
    }

    pub(crate) fn read_stdin_into(
        &mut self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        buf_addr: u64,
        count: usize,
    ) -> i64 {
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

    pub(crate) fn handle_write(
        &mut self,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        fd: i32,
        buf_addr: u64,
        raw_count: u64,
    ) -> Result<i64, EmuExit> {
        let space = isa.default_space;
        let is_guest_file = self.fs.files.contains_key(&fd);
        let is_special = self.special_fds.fds.contains_key(&fd);
        let is_sock = self.net.is_socket_fd(fd);
        let is_pipe = self.procs.has_write_pipe(fd);
        let stdio = self.stdio_stream_of(fd);
        if !is_guest_file
            && !is_special
            && !is_sock
            && !is_pipe
            && !matches!(stdio, Some(StdioStream::Stdout | StdioStream::Stderr))
        {
            return Ok(EBADF);
        }
        let count = (raw_count as usize).min(MAX_IO_CHUNK);
        let mut data = vec![0u8; count];
        if count > 0
            && mmu
                .read_bytes(Address::new(space, buf_addr), &mut data)
                .is_err()
        {
            return Ok(EFAULT);
        }
        if is_guest_file {
            return Ok(self.guest_file_write(fd, &data).unwrap_or(EBADF));
        }
        if is_special {
            return Ok(self
                .special_fd_write(isa.endian, fd, &data)
                .unwrap_or(EBADF));
        }
        if is_sock {
            return match self.socket_send_bytes(fd, &data, None, 0)? {
                NetStep::Return(r) => Ok(r),
                NetStep::Switched => Ok(EAGAIN),
            };
        }
        if is_pipe {
            return Ok(self.procs.write_pipe(fd, &data).map_or(EBADF, |n| n as i64));
        }
        if let Some(stream) = stdio {
            return self.write_to_stdio_stream(stream, &data);
        }
        Ok(EBADF)
    }

    pub(crate) fn handle_writev(
        &mut self,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        fd: i32,
        iov_addr: u64,
        raw_iovcnt: u64,
    ) -> Result<i64, EmuExit> {
        let space = isa.default_space;
        let ptr_size = if isa.addr_bits <= 32 { 4 } else { 8 };
        let endian = isa.endian;
        let is_guest_file = self.fs.files.contains_key(&fd);
        let is_special = self.special_fds.fds.contains_key(&fd);
        let is_sock = self.net.is_socket_fd(fd);
        let is_pipe = self.procs.has_write_pipe(fd);
        let stdio = self.stdio_stream_of(fd);
        if !is_guest_file
            && !is_special
            && !is_sock
            && !is_pipe
            && !matches!(stdio, Some(StdioStream::Stdout | StdioStream::Stderr))
        {
            return Ok(EBADF);
        }
        let signed_cnt = if ptr_size <= 4 {
            i64::from(raw_iovcnt as i32)
        } else {
            raw_iovcnt as i64
        };
        if !(0..=1024).contains(&signed_cnt) {
            return Ok(EINVAL);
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
                    Some(written) if written >= 0 => total += written as usize,
                    Some(err) if total == 0 => return Ok(err),
                    _ => return Ok(total as i64),
                }
            } else if is_special {
                match self.special_fd_write(endian, fd, &data) {
                    Some(written) if written >= 0 => total += written as usize,
                    Some(err) if total == 0 => return Ok(err),
                    _ => return Ok(total as i64),
                }
            } else if is_sock {
                match self.socket_send_bytes(fd, &data, None, 0)? {
                    NetStep::Return(written) if written >= 0 => total += written as usize,
                    NetStep::Return(err) if total == 0 => return Ok(err),
                    _ => return Ok(total as i64),
                }
            } else if is_pipe {
                if let Some(written) = self.procs.write_pipe(fd, &data) {
                    total += written;
                } else {
                    return Ok(if total == 0 { EBADF } else { total as i64 });
                }
            } else if let Some(stream) = stdio {
                let written = self.write_to_stdio_stream(stream, &data)?;
                if written < 0 {
                    return Ok(if total == 0 { written } else { total as i64 });
                }
                total += written as usize;
            }
        }
        if faulted && total == 0 {
            Ok(EFAULT)
        } else {
            Ok(total as i64)
        }
    }

    pub(crate) fn handle_read(
        &mut self,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        insn_addr: Address,
        args: &[u64; 3],
    ) -> Result<IoStep, EmuExit> {
        let fd = args[0] as i32;
        let buf_addr = args[1];
        let raw_count = args[2];
        let space = isa.default_space;
        let count = (raw_count as usize).min(MAX_IO_CHUNK);
        if let Some(ret) = self.guest_file_read(mmu, space, fd, buf_addr, raw_count, cpu.icount) {
            return Ok(IoStep::Return(ret));
        }
        if let Some(ret) = self.special_fd_read(mmu, isa, cpu.icount, fd, buf_addr, raw_count) {
            return Ok(IoStep::Return(ret));
        }
        if self.net.is_socket_fd(fd) {
            return match self.socket_recv_bytes(
                cpu,
                mmu,
                isa,
                SockRecvReq {
                    insn_addr,
                    fd,
                    max_len: count,
                    flags: 0,
                },
            )? {
                SocketRecvResult::Switched => Ok(IoStep::Switched),
                SocketRecvResult::Err(e) => Ok(IoStep::Return(e)),
                SocketRecvResult::Data(bytes, _peer) => {
                    if !bytes.is_empty()
                        && mmu
                            .write_bytes(Address::new(space, buf_addr), &bytes)
                            .is_err()
                    {
                        Ok(IoStep::Return(EFAULT))
                    } else {
                        Ok(IoStep::Return(bytes.len() as i64))
                    }
                }
            };
        }
        if let Some(chunk) = self.procs.peek_pipe(fd, count) {
            if chunk.is_empty() {
                if self.procs.pipe_has_writers(fd) {
                    if !self.is_fd_nonblock(fd)
                        && self.try_coop_yield_blocked(cpu, mmu, isa, insn_addr)?
                    {
                        return Ok(IoStep::Switched);
                    }
                    if self.is_fd_nonblock(fd) {
                        return Ok(IoStep::Return(EAGAIN));
                    }
                }
                return Ok(IoStep::Return(0));
            }
            return if mmu
                .write_bytes(Address::new(space, buf_addr), &chunk)
                .is_ok()
            {
                self.procs.consume_pipe(fd, chunk.len());
                Ok(IoStep::Return(chunk.len() as i64))
            } else {
                Ok(IoStep::Return(EFAULT))
            };
        }
        if matches!(self.stdio_stream_of(fd), Some(StdioStream::Stdin)) {
            return Ok(IoStep::Return(
                self.read_stdin_into(mmu, space, buf_addr, count),
            ));
        }
        Ok(IoStep::Return(EBADF))
    }

    pub(crate) fn handle_readv(
        &mut self,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        insn_addr: Address,
        args: &[u64; 3],
    ) -> Result<IoStep, EmuExit> {
        let fd = args[0] as i32;
        let iov_addr = args[1];
        let raw_iovcnt = args[2];
        let space = isa.default_space;
        let ptr_size = if isa.addr_bits <= 32 { 4 } else { 8 };
        let endian = isa.endian;
        let signed_cnt = if ptr_size <= 4 {
            i64::from(raw_iovcnt as i32)
        } else {
            raw_iovcnt as i64
        };
        if !(0..=1024).contains(&signed_cnt) {
            return Ok(IoStep::Return(EINVAL));
        }
        let mut total = 0i64;
        let entry_size = (ptr_size * 2) as u64;
        for i in 0..signed_cnt as u64 {
            let Some(base_off) = i
                .checked_mul(entry_size)
                .and_then(|d| iov_addr.checked_add(d))
            else {
                return Ok(IoStep::Return(EFAULT));
            };
            let Ok(ptr) = mmu.read_int(Address::new(space, base_off), ptr_size, endian) else {
                return Ok(IoStep::Return(EFAULT));
            };
            let Ok(len) = mmu.read_int(
                Address::new(space, base_off.wrapping_add(ptr_size as u64)),
                ptr_size,
                endian,
            ) else {
                return Ok(IoStep::Return(EFAULT));
            };
            if len == 0 {
                continue;
            }
            let rargs = [fd as u64, ptr as u64, len as u64];
            match self.handle_read(cpu, mmu, isa, insn_addr, &rargs)? {
                IoStep::Switched if total == 0 => return Ok(IoStep::Switched),
                IoStep::Switched => break,
                IoStep::Return(n) if n > 0 => {
                    total += n;
                    if (n as u64) < (len as u64) {
                        break;
                    }
                }
                IoStep::Return(0) => break,
                IoStep::Return(err) if total == 0 => return Ok(IoStep::Return(err)),
                IoStep::Return(_) => break,
            }
        }
        Ok(IoStep::Return(total))
    }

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
        let is_prot_none = (a[2] & 7) == 0;
        if !is_prot_none && a[1] > 0 {
            let Some(need) = align_up_checked(a[1], PAGE_SIZE as u64) else {
                return ENOMEM;
            };
            if let Err(err) = self.check_ram_budget(mmu, need) {
                return err;
            }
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
        let tls_base = if (flags as u64) & USER_DESC_SEG_NOT_PRESENT != 0 {
            0
        } else {
            base as u64
        };
        cpu.seg_bases.gs_base = tls_base;
        set_opt_reg(cpu, isa, "GS_OFFSET", tls_base);
        0
    }

    /// Handle `brk(req)` enforcing `limits.max_ram_bytes`.
    pub(crate) fn handle_brk(&mut self, mmu: &mut SoftMmu, space: AddressSpaceId, req: u64) -> i64 {
        if req == 0 || req < self.brk_base {
            return self.brk_cur as i64;
        }
        let Some(new_brk) = align_up_checked(req, PAGE_SIZE as u64) else {
            return self.brk_cur as i64;
        };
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
            || self.check_ram_budget(mmu, delta).is_err()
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

    pub(crate) fn handle_pipe_in_regs(
        &mut self,
        cpu: &mut CpuState,
        isa: &IsaInfo,
        addr: Address,
    ) -> Result<i64, EmuExit> {
        let Some(rfd) = self.alloc_fd_number() else {
            return Ok(EMFILE);
        };
        let Some(wfd) = self.alloc_fd_number_skipping(rfd) else {
            return Ok(EMFILE);
        };
        cpu.set_reg(isa, MIPS_PIPE_SECOND_REG, u128::from(wfd as u32))
            .map_err(|e| EmuExit::HostTrap(format!("{addr}: MIPS pipe: {e}")))?;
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
        flags: u64,
    ) -> i64 {
        if flags & !(O_CLOEXEC_FLAG | O_NONBLOCK_FLAG) != 0 {
            return EINVAL;
        }
        let Some(_second_end) = out_ptr.checked_add(8) else {
            return EFAULT;
        };
        let Some(rfd) = self.alloc_fd_number() else {
            return EMFILE;
        };
        let Some(wfd) = self.alloc_fd_number_skipping(rfd) else {
            return EMFILE;
        };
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
            let _r = self.pipe_fds.insert(rfd);
            let _w = self.pipe_fds.insert(wfd);
            self.procs.alloc_pipe(rfd, wfd);
            if flags & O_CLOEXEC_FLAG != 0 {
                self.set_fd_cloexec(rfd, true);
                self.set_fd_cloexec(wfd, true);
            }
            if flags & O_NONBLOCK_FLAG != 0 {
                self.set_fd_nonblock(rfd, true);
                self.set_fd_nonblock(wfd, true);
            }
            0
        } else {
            mmu.restore_undo(&undo);
            EFAULT
        }
    }

    pub(crate) fn check_mprotect_ram_budget(
        &self,
        mmu: &SoftMmu,
        base: u64,
        raw_len: u64,
        prot: u64,
    ) -> Result<(), i64> {
        if (prot & 7) == 0 || raw_len == 0 {
            return Ok(());
        }
        let len = align_up_checked(raw_len, PAGE_SIZE as u64).ok_or(ENOMEM)?;
        let end = base.checked_add(len).ok_or(ENOMEM)?;
        if self.reserved.overlaps(base, end) {
            self.check_ram_budget(mmu, len)?;
        }
        Ok(())
    }
}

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

pub(crate) fn rlim_infinity(isa: &IsaInfo, ext: Option<ExtLinuxAbi>) -> u64 {
    if ext == Some(ExtLinuxAbi::MipsO32) {
        MIPS_O32_RLIM_INFINITY
    } else if isa.addr_bits <= 32 {
        u64::from(u32::MAX)
    } else {
        u64::MAX
    }
}

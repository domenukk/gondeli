// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room `qemu-user`-style Linux user-mode ABI shim (`x86_64`, `aarch64`, `arm`,
//! `riscv64`, plus the i386, MIPS O32/N64, PPC64, and LoongArch64 tables in
//! [`crate::linux_abi_ext`]).
//!
//! Pure portable Rust (`#![forbid(unsafe_code)]`, `wasm32`-clean, identical semantics on macOS,
//! Linux, Windows, and WASM). Supports bounded in-memory `CowVfs` + OCI/rootfs tarballs,
//! portable mock & host sockets, poll/select/epoll, TTY ioctls, `eventfd`/`timerfd`/`signalfd`/
//! `memfd`, cooperative `fork`/`execve`/`#!` shebangs, `MAP_SHARED` writeback, syscall hooks,
//! and hard [`crate::UntrustedLimits`] enforcement.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use gndli_core::{Address, ArchId, FastSet, new_fast_set};
use gndli_sleigh::IsaInfo;

use crate::elf_interp::{BRK_GAP, EXEC_STACK_HEADROOM};
use crate::error::EmuExit;
use crate::linux_abi_ext::ExtLinuxAbi;
use crate::linux_user_config::{HostFsMode, HostFsPolicy, StdioHooks};
use crate::linux_user_fd::StdioStream;
use crate::linux_user_fs::GuestFs;
use crate::linux_user_hooks::{
    SyscallEvent, SyscallHookAction, SyscallHookSlot, SyscallTraceEntry,
};
use crate::linux_user_io::{IoStep, clone_tls_args, rlim_infinity};
use crate::linux_user_limits::{DeadlineTracker, UntrustedLimits};
use crate::linux_user_mmap::SharedMapping;
use crate::linux_user_net::{NetState, NetStep};
use crate::linux_user_proc::{
    CachedSyscallAbi, ProcState, WaitSpec, echild, is_wnohang, load_exec_elf, read_execve_args,
    read_execve_ptrs, read_syscall_abi_cached, reset_cpu_for_exec, set_sp_reg, write_wait_status,
    write_waitid_siginfo,
};
use crate::linux_user_special_fds::SpecialFdTable;
pub use crate::linux_user_stack::{
    AT_BASE, AT_CLKTCK, AT_EGID, AT_ENTRY, AT_EUID, AT_EXECFN, AT_FLAGS, AT_GID, AT_HWCAP, AT_NULL,
    AT_PAGESZ, AT_PHDR, AT_PHENT, AT_PHNUM, AT_RANDOM, AT_SECURE, AT_UID, DEFAULT_BRK_BASE,
    DEFAULT_MMAP_BASE, DEFAULT_STACK_TOP, set_tls_pointer,
};
use crate::linux_user_stack::{align_up, align_up_checked, set_opt_reg, write_cstr};
pub(crate) use crate::linux_user_syscalls::SysOp;
use crate::linux_user_syscalls::decode_syscall_num;
use crate::linux_user_threads::{
    CLONE_THREAD, CLONE_VM, CoopStep, EAGAIN, HIGH_MMAP_BASE_64, ReservationSet, SwitchSyncInfo,
    ThreadState, handle_sched_getaffinity, write_ext_ret, write_ret as write_syscall_ret,
};
use crate::linux_user_tty::TtyState;
use crate::mem::{PAGE_SIZE, SoftMmu};
use crate::overlay_handlers::{NondetSource, SyscallHandler, SyscallKind, splitmix64};
use crate::state::CpuState;
use crate::user_sanitizers::UserSanitizerSuite;
use crate::vmi::{VmiBus, VmiEvent, VmiGuestSyscall};

// POSIX errno constants (returned negated).
pub(crate) const EBADF: i64 = -9;
pub(crate) const EFAULT: i64 = -14;
pub(crate) const EINVAL: i64 = -22;
const ENOSYS: i64 = -38;
const AT_EMPTY_PATH: u64 = 0x1000;
/// Linux `SIGURG` (Go async preemption signal; benign under `tgkill`).
const SIGURG: u64 = 23;
/// `128 + signo` shell-style exit code base for fatal signals.
const SIGNAL_EXIT_BASE: i32 = 128;
/// `waitid` `P_ALL` / `P_PID` / `P_PGID` constants.
const P_ALL: u64 = 0;
const P_PID: u64 = 1;
const P_PGID: u64 = 2;

// x86-64 arch_prctl subcodes.
const ARCH_SET_GS: u64 = 0x1001;
const ARCH_SET_FS: u64 = 0x1002;
const ARCH_GET_FS: u64 = 0x1003;
const ARCH_GET_GS: u64 = 0x1004;

/// Deterministic portable Linux user-mode execution environment.
#[derive(Clone, Debug)]
pub struct LinuxUserEnv {
    pub(crate) stdin: Vec<u8>,
    pub(crate) stdin_pos: usize,
    pub(crate) stdout: Vec<u8>,
    pub(crate) stderr: Vec<u8>,
    pub(crate) total_output_bytes: usize,
    pub(crate) standalone_vfs_bytes: usize,
    pub(crate) brk_base: u64,
    pub(crate) brk_cur: u64,
    pub(crate) mmap_next: u64,
    pub(crate) mmap_high_next: u64,
    pub(crate) reserved: ReservationSet,
    pub(crate) rng_state: u64,
    pub(crate) tid_address: u64,
    pub(crate) robust_list: u64,
    pub(crate) pid: u32,
    pub(crate) ppid: u32,
    pub(crate) tid: u32,
    pub(crate) uid: u32,
    pub(crate) gid: u32,
    pub(crate) umask_val: u32,
    pub(crate) cwd: String,
    pub(crate) next_fd: i32,
    pub(crate) stdio_open: [bool; 3],
    pub(crate) stdio_aliases: BTreeMap<i32, StdioStream>,
    pub(crate) fd_cloexec: FastSet<i32>,
    pub(crate) fd_nonblock: FastSet<i32>,
    pub(crate) epoll_fds: FastSet<i32>,
    pub(crate) pipe_fds: FastSet<i32>,
    pub(crate) threads: ThreadState,
    pub(crate) procs: ProcState,
    pub(crate) tty: TtyState,
    pub(crate) special_fds: SpecialFdTable,
    pub(crate) net: NetState,
    pub(crate) shared_maps: Vec<SharedMapping>,
    pub(crate) page_size: u64,
    pub(crate) secure: bool,
    pub(crate) sandbox_policy: HostFsPolicy,
    pub(crate) limits: UntrustedLimits,
    pub(crate) deadline: DeadlineTracker,
    pub(crate) vmi: Option<VmiBus>,
    pub(crate) user_sanitizers: Option<Arc<Mutex<UserSanitizerSuite>>>,
    pub(crate) exit_code: Option<i32>,
    pub(crate) fs: GuestFs,
    pub(crate) host_fs_mode: HostFsMode,
    pub(crate) stdio: StdioHooks,
    pub(crate) syscall_hook: SyscallHookSlot,
    pub(crate) syscall_trace: Vec<SyscallTraceEntry>,
    pub(crate) syscall_trace_limit: usize,
    pub(crate) syscall_seq: u64,
    abi_cache: Option<Box<CachedSyscallAbi>>,
}

impl Default for LinuxUserEnv {
    fn default() -> Self {
        Self::new()
    }
}

impl LinuxUserEnv {
    /// Create a new environment with deterministic default IDs, memory layout, and PRNG seed.
    #[must_use]
    pub fn new() -> Self {
        Self {
            stdin: Vec::new(),
            stdin_pos: 0,
            stdout: Vec::new(),
            stderr: Vec::new(),
            total_output_bytes: 0,
            standalone_vfs_bytes: 0,
            brk_base: DEFAULT_BRK_BASE,
            brk_cur: DEFAULT_BRK_BASE,
            mmap_next: DEFAULT_MMAP_BASE,
            mmap_high_next: HIGH_MMAP_BASE_64,
            reserved: ReservationSet::default(),
            rng_state: 0x676f_6e64_656c_6931,
            tid_address: 0,
            robust_list: 0,
            pid: 1000,
            ppid: 1000,
            tid: 1000,
            uid: 1000,
            gid: 1000,
            umask_val: 0o022,
            cwd: "/".to_string(),
            next_fd: 3,
            stdio_open: [true, true, true],
            stdio_aliases: BTreeMap::new(),
            fd_cloexec: new_fast_set(),
            fd_nonblock: new_fast_set(),
            epoll_fds: new_fast_set(),
            pipe_fds: new_fast_set(),
            threads: ThreadState::new(1000),
            procs: ProcState::new(1000),
            tty: TtyState::new(1000),
            special_fds: SpecialFdTable::default(),
            net: NetState::new(),
            shared_maps: Vec::new(),
            page_size: PAGE_SIZE as u64,
            secure: false,
            sandbox_policy: HostFsPolicy::Permitted,
            limits: UntrustedLimits::default(),
            deadline: DeadlineTracker::default(),
            vmi: None,
            user_sanitizers: None,
            exit_code: None,
            fs: GuestFs::default(),
            host_fs_mode: HostFsMode::HermeticOnly,
            stdio: StdioHooks::default(),
            syscall_hook: SyscallHookSlot::default(),
            syscall_trace: Vec::new(),
            syscall_trace_limit: 0,
            syscall_seq: 0,
            abi_cache: None,
        }
    }

    /// Replace the mock `stdin` buffer and reset the read cursor to `0`.
    pub fn set_stdin(&mut self, data: Vec<u8>) {
        self.stdin = data;
        self.stdin_pos = 0;
    }

    /// Override the deterministic PRNG seed used by `getrandom` (when no TTD source is active).
    pub fn set_rng_seed(&mut self, seed: u64) {
        self.rng_state = seed.max(1);
    }

    /// Override the initial `brk` base (page-aligned upward).
    pub fn set_brk_base(&mut self, base: u64) {
        let aligned = align_up(base, PAGE_SIZE as u64);
        self.brk_base = aligned;
        self.brk_cur = aligned;
    }

    /// Override the anonymous `mmap` allocation cursor.
    pub fn set_mmap_base(&mut self, base: u64) {
        self.mmap_next = align_up(base, PAGE_SIZE as u64);
    }

    /// Register an in-memory static ELF image executable via guest `execve(guest_path, ...)`.
    pub fn register_exec_image(&mut self, guest_path: impl Into<String>, elf_bytes: Vec<u8>) {
        let _prev = self.procs.exec_images.insert(guest_path.into(), elf_bytes);
    }

    /// Borrow captured `stdout` bytes.
    #[must_use]
    pub fn stdout(&self) -> &[u8] {
        &self.stdout
    }

    /// Borrow captured `stderr` bytes.
    #[must_use]
    pub fn stderr(&self) -> &[u8] {
        &self.stderr
    }

    /// Return the guest exit code if `exit` or `exit_group` was called.
    #[must_use]
    pub const fn exit_code(&self) -> Option<i32> {
        self.exit_code
    }

    /// Return the currently executing cooperative guest thread ID (`TID`).
    #[must_use]
    pub const fn active_tid(&self) -> u32 {
        self.tid
    }

    /// Attach or detach a shared [`UserSanitizerSuite`] for cooperative `Tsan4B` synchronization.
    pub fn set_user_sanitizers(&mut self, suite: Option<Arc<Mutex<UserSanitizerSuite>>>) {
        if let Some(ref shared) = suite
            && let Ok(mut guard) = shared.lock()
        {
            guard.active_tid = self.tid;
        }
        self.user_sanitizers = suite;
    }

    pub(crate) fn sync_tsan_on_switch(&self, sync: SwitchSyncInfo) {
        let Some(ref shared) = self.user_sanitizers else {
            return;
        };
        if let Ok(mut guard) = shared.lock() {
            guard.active_tid = self.tid;
            if let Some(tsan) = guard.tsan.as_mut() {
                if let Some(child_tid) = sync.joined_child_tid {
                    tsan.on_thread_join(self.tid, child_tid);
                }
                if let Some(uaddr) = sync.woken_futex_addr {
                    tsan.on_mutex_lock(self.tid, uaddr);
                }
            }
        }
    }

    fn notify_tsan_thread_create(&self, parent_tid: u32, child_tid: u32) {
        let Some(ref shared) = self.user_sanitizers else {
            return;
        };
        if let Ok(mut guard) = shared.lock()
            && let Some(tsan) = guard.tsan.as_mut()
        {
            tsan.on_thread_create(parent_tid, child_tid);
        }
    }

    fn notify_tsan_mutex_unlock(&self, tid: u32, uaddr: u64) {
        let Some(ref shared) = self.user_sanitizers else {
            return;
        };
        if let Ok(mut guard) = shared.lock()
            && let Some(tsan) = guard.tsan.as_mut()
        {
            tsan.on_mutex_unlock(tid, uaddr);
        }
    }

    fn next_rand_bytes(
        &mut self,
        icount: u64,
        buf: &mut [u8],
        nondet: Option<&mut dyn NondetSource>,
    ) -> Result<(), EmuExit> {
        if let Some(src) = nondet {
            src.next_random(icount, buf).map_err(EmuExit::HostTrap)?;
            return Ok(());
        }
        for chunk in buf.chunks_mut(8) {
            self.rng_state = splitmix64(self.rng_state ^ icount);
            let bytes = self.rng_state.to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }
        Ok(())
    }

    fn record_trace_if_enabled(&mut self, event: &SyscallEvent, ret: i64, overridden: bool) {
        if self.syscall_trace_limit == 0 || self.syscall_trace.len() >= self.syscall_trace_limit {
            return;
        }
        let seq = self.syscall_seq;
        self.syscall_seq = self.syscall_seq.saturating_add(1);
        self.syscall_trace.push(SyscallTraceEntry {
            seq,
            pid: event.pid,
            tid: event.tid,
            pc: event.pc,
            num: event.num,
            name: event.name.clone(),
            args: event.args,
            ret,
            overridden,
        });
    }

    fn execute_execve(
        &mut self,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        path: String,
        argv: Vec<String>,
        envp: Vec<String>,
    ) -> Result<Option<i64>, EmuExit> {
        let space = isa.default_space;
        let (image, resolved_argv) = match self.resolve_exec_target(&path, argv) {
            Ok(pair) => pair,
            Err(e) => return Ok(Some(e)),
        };
        let interp = match self.resolve_exec_interp(&image) {
            Ok(interp) => interp,
            Err(e) => return Ok(Some(e)),
        };
        let prev_mem = mmu.snapshot();
        let prev_cpu = cpu.clone();
        let loaded = match load_exec_elf(&image, interp.as_deref(), mmu, space, isa) {
            Ok(l) => l,
            Err(e) => return Ok(Some(e)),
        };
        if let Some(limit) = self.limits.max_ram_bytes {
            let mapped = (mmu.mapped_page_count() as u64).saturating_mul(PAGE_SIZE as u64);
            if mapped > limit {
                *cpu = prev_cpu;
                mmu.restore(&prev_mem);
                return Ok(Some(-12));
            }
        }
        if let Err(e) = reset_cpu_for_exec(cpu, isa, &loaded) {
            *cpu = prev_cpu;
            mmu.restore(&prev_mem);
            return Ok(Some(e));
        }
        let effective_env = if self.limits.scrub_env {
            self.limits.build_guest_env(&envp)
        } else {
            envp
        };
        let argv_refs: Vec<&str> = resolved_argv.iter().map(String::as_str).collect();
        let envp_refs: Vec<&str> = effective_env.iter().map(String::as_str).collect();
        if self
            .setup_initial_stack(
                cpu,
                mmu,
                isa,
                DEFAULT_STACK_TOP - EXEC_STACK_HEADROOM,
                &argv_refs,
                &envp_refs,
                &loaded.auxv,
            )
            .is_err()
        {
            *cpu = prev_cpu;
            mmu.restore(&prev_mem);
            return Ok(Some(EFAULT));
        }
        self.set_brk_base(loaded.max_end.saturating_add(BRK_GAP));
        self.mmap_next = loaded.mmap_floor;
        self.mmap_high_next = HIGH_MMAP_BASE_64;
        self.reserved = ReservationSet::default();
        self.shared_maps.clear();
        self.tid_address = 0;
        self.robust_list = 0;
        self.tid = self.pid;
        self.threads = ThreadState::new(self.tid);
        self.sync_tsan_on_switch(SwitchSyncInfo::default());
        let cur_pid = self.pid;
        self.procs.children.retain(|_, child| child.ppid != cur_pid);
        self.net.epolls.clear();
        self.epoll_fds.clear();
        self.close_cloexec_fds();
        Ok(None)
    }

    fn handle_signal_delivery(
        &mut self,
        sig: u64,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
    ) -> Result<Option<i32>, EmuExit> {
        let ptr_size: usize = if isa.addr_bits <= 32 { 4 } else { 8 };
        if sig == 0 || sig == SIGURG {
            return Ok(None);
        }
        if sig <= 64 {
            let bit = 1u64 << (sig - 1);
            let blocked = (self.threads.sigmask & bit) != 0;
            if self
                .special_fds
                .deliver_signal(sig as u32, self.pid, self.uid)
                && blocked
            {
                return Ok(None);
            }
        }
        if self.threads.handler_addr(sig, ptr_size, isa.endian) == 1 {
            return Ok(None);
        }
        let code = SIGNAL_EXIT_BASE + (sig as i32);
        self.finish_proc_exit(code, cpu, mmu, isa)
    }
}

impl SyscallHandler for LinuxUserEnv {
    fn handle_syscall(
        &mut self,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        addr: Address,
        _kind: SyscallKind,
        nondet: Option<&mut dyn NondetSource>,
    ) -> Result<Option<i32>, EmuExit> {
        self.deadline.check(&self.limits, cpu.icount)?;

        let resolved = read_syscall_abi_cached(&mut self.abi_cache, cpu, mmu, isa, addr)?;
        let (ret_vn, ext) = (resolved.ret_vn, resolved.ext);
        let mut args = resolved.abi.args;
        let raw_num = resolved.abi.num;
        let op = match ext {
            Some(ext_abi) => ext_abi.decode(raw_num),
            None => decode_syscall_num(isa.arch, raw_num),
        };
        if resolved.stack_fault {
            write_syscall_ret(cpu, isa, EFAULT, addr)?;
            return Ok(None);
        }

        let need_event = self.syscall_hook.is_some() || self.syscall_trace_limit > 0;
        let mut hook_event = need_event.then(|| SyscallEvent {
            pid: self.pid,
            tid: self.tid,
            pc: addr.offset,
            arch: isa.arch,
            num: raw_num,
            name: op.name().to_string(),
            args,
        });
        let mut overridden = false;
        let mut pre_override: Option<i64> = None;
        if let Some(ref mut ev) = hook_event
            && self.syscall_hook.is_some()
        {
            match self.syscall_hook.on_enter(ev, cpu, mmu, isa) {
                SyscallHookAction::Continue => {}
                SyscallHookAction::OverrideArgs(new_args) => {
                    args = new_args;
                    ev.args = new_args;
                }
                SyscallHookAction::OverrideReturn(val) => {
                    overridden = true;
                    pre_override = Some(val);
                }
                SyscallHookAction::Abort(msg) => return Err(EmuExit::HostTrap(msg)),
            }
        }

        let space = isa.default_space;
        let ptr_size: usize = if isa.addr_bits <= 32 { 4 } else { 8 };
        let endian = isa.endian;

        let mut ret: i64 = if let Some(forced) = pre_override {
            forced
        } else if let Some(net_step) = self.handle_net_syscall(
            normalize_arm_send_recv(op, &mut args),
            cpu,
            mmu,
            isa,
            addr,
            &args,
        )? {
            match net_step {
                NetStep::Return(v) => v,
                NetStep::Switched => return Ok(None),
            }
        } else {
            match op {
                SysOp::Exit => {
                    let code = args[0] as i32;
                    let exiting_tid = self.tid;
                    if self.tid_address != 0 {
                        let written =
                            mmu.write_int(Address::new(space, self.tid_address), 0, 4, endian);
                        debug_assert!(written.is_ok() || self.tid_address == 0);
                        self.threads
                            .record_exited_tid_addr(self.tid_address, exiting_tid);
                        self.threads.record_woken_futex_addr(self.tid_address);
                        self.notify_tsan_mutex_unlock(exiting_tid, self.tid_address);
                        let _w = self.threads.wake_futex_with_join(
                            self.tid_address,
                            usize::MAX,
                            Some(exiting_tid),
                        );
                    }
                    if let Some(next) = self.threads.pop_next_runnable() {
                        let sync =
                            self.threads
                                .switch_to(cpu, &mut self.tid, &mut self.tid_address, next);
                        self.sync_tsan_on_switch(sync);
                        return Ok(None);
                    }
                    if let Some(ref ev) = hook_event {
                        self.record_trace_if_enabled(ev, i64::from(code), overridden);
                    }
                    return self.finish_proc_exit(code, cpu, mmu, isa);
                }
                SysOp::ExitGroup => {
                    let code = args[0] as i32;
                    if let Some(ref ev) = hook_event {
                        self.record_trace_if_enabled(ev, i64::from(code), overridden);
                    }
                    return self.finish_proc_exit(code, cpu, mmu, isa);
                }
                SysOp::Write => self.handle_write(mmu, isa, args[0] as i32, args[1], args[2])?,
                SysOp::Writev => self.handle_writev(mmu, isa, args[0] as i32, args[1], args[2])?,
                SysOp::Read => {
                    let rargs = [args[0], args[1], args[2]];
                    match self.handle_read(cpu, mmu, isa, addr, &rargs)? {
                        IoStep::Return(v) => v,
                        IoStep::Switched => return Ok(None),
                    }
                }
                SysOp::Readv => {
                    let rargs = [args[0], args[1], args[2]];
                    match self.handle_readv(cpu, mmu, isa, addr, &rargs)? {
                        IoStep::Return(v) => v,
                        IoStep::Switched => return Ok(None),
                    }
                }
                SysOp::Brk => self.handle_brk(mmu, space, args[0]),
                SysOp::Mmap | SysOp::Mmap2 | SysOp::OldMmap => {
                    self.dispatch_mmap(op, mmu, isa, &args)
                }
                SysOp::Munmap => {
                    if let Some(len) = align_up_checked(args[1], PAGE_SIZE as u64)
                        && let Some(end) = args[0].checked_add(len)
                    {
                        let _flushed = self.flush_shared_range(mmu, space, args[0], end, true);
                    }
                    crate::linux_user_helpers::handle_munmap(
                        mmu,
                        space,
                        args[0],
                        args[1],
                        &mut self.reserved,
                    )
                }
                SysOp::Mprotect => {
                    if let Err(err) = self.check_mprotect_ram_budget(mmu, args[0], args[1], args[2])
                    {
                        err
                    } else {
                        crate::linux_user_helpers::handle_mprotect(
                            mmu,
                            space,
                            args[0],
                            args[1],
                            args[2],
                            &mut self.reserved,
                        )
                    }
                }
                SysOp::Msync => self.sys_msync(mmu, space, args[0], args[1], args[2]),
                SysOp::Close => self.close_fd_full(args[0] as i32),
                SysOp::Madvise | SysOp::Prctl => 0,
                SysOp::Ioctl => {
                    self.handle_ioctl(mmu, space, endian, args[0] as i32, args[1], args[2])
                }
                SysOp::Fcntl => self.sys_fcntl_full(args[0] as i32, args[1], args[2]),
                SysOp::Eventfd => self.sys_eventfd(args[0], 0),
                SysOp::Eventfd2 => self.sys_eventfd(args[0], args[1]),
                SysOp::TimerfdCreate => self.sys_timerfd_create(args[0], args[1]),
                SysOp::TimerfdSettime => {
                    self.sys_timerfd_settime(mmu, space, ptr_size, endian, cpu.icount, &args)
                }
                SysOp::TimerfdGettime => {
                    self.sys_timerfd_gettime(mmu, isa, cpu.icount, args[0] as i32, args[1])
                }
                SysOp::Signalfd => {
                    let sargs = [args[0], args[1], args[2], 0, 0, 0];
                    self.sys_signalfd4(mmu, space, endian, &sargs)
                }
                SysOp::Signalfd4 => self.sys_signalfd4(mmu, space, endian, &args),
                SysOp::MemfdCreate => self.sys_memfd_create(mmu, space, args[0], args[1]),
                SysOp::RtSigaction => self.threads.handle_rt_sigaction(mmu, isa, &args),
                SysOp::RtSigprocmask => self.threads.handle_rt_sigprocmask(mmu, isa, &args),
                SysOp::Sigaltstack => self.threads.handle_sigaltstack(mmu, isa, &args),
                SysOp::RtSigreturn => {
                    if let Some(saved) = self.threads.sig_frames.pop() {
                        let icount = cpu.icount;
                        *cpu = saved;
                        cpu.icount = icount;
                        cpu.sync_pc_to_reg();
                        return Ok(None);
                    }
                    0
                }
                SysOp::SchedGetaffinity => {
                    handle_sched_getaffinity(mmu, space, args[1], args[2], ptr_size, endian)
                }
                SysOp::SchedYield => {
                    match self.threads.yield_current(
                        cpu,
                        isa,
                        addr,
                        &mut self.tid,
                        &mut self.tid_address,
                        false,
                    )? {
                        CoopStep::Return(v) => v,
                        CoopStep::Switched(sync) => {
                            self.sync_tsan_on_switch(sync);
                            return Ok(None);
                        }
                    }
                }
                SysOp::Nanosleep => {
                    match self.threads.yield_current(
                        cpu,
                        isa,
                        addr,
                        &mut self.tid,
                        &mut self.tid_address,
                        true,
                    )? {
                        CoopStep::Return(v) => v,
                        CoopStep::Switched(sync) => {
                            self.sync_tsan_on_switch(sync);
                            return Ok(None);
                        }
                    }
                }
                SysOp::Pipe if matches!(ext, Some(ExtLinuxAbi::MipsO32 | ExtLinuxAbi::MipsN64)) => {
                    self.handle_pipe_in_regs(cpu, isa, addr)?
                }
                SysOp::Pipe => self.handle_pipe(mmu, space, endian, args[0], 0),
                SysOp::Pipe2 => self.handle_pipe(mmu, space, endian, args[0], args[1]),
                SysOp::SetThreadArea => self.handle_set_thread_area(cpu, mmu, isa, args[0]),
                SysOp::Ugetrlimit => crate::linux_user_helpers::handle_ugetrlimit(
                    mmu,
                    space,
                    endian,
                    args[1],
                    ptr_size,
                    rlim_infinity(isa, ext),
                ),
                SysOp::RiscvHwprobe => crate::linux_user_helpers::handle_riscv_hwprobe(
                    mmu, space, endian, args[0], args[1],
                ),
                SysOp::SetTidAddress => {
                    self.tid_address = args[0];
                    i64::from(self.tid)
                }
                SysOp::SetRobustList => {
                    self.robust_list = args[0];
                    0
                }
                SysOp::ArchPrctl => {
                    let code = args[0];
                    let val = args[1];
                    match code {
                        ARCH_SET_FS => {
                            cpu.seg_bases.fs_base = val;
                            set_opt_reg(cpu, isa, "FS_OFFSET", val);
                            0
                        }
                        ARCH_GET_FS => {
                            if mmu
                                .write_int(
                                    Address::new(space, val),
                                    u128::from(cpu.seg_bases.fs_base),
                                    8,
                                    endian,
                                )
                                .is_err()
                            {
                                EFAULT
                            } else {
                                0
                            }
                        }
                        ARCH_SET_GS => {
                            cpu.seg_bases.gs_base = val;
                            set_opt_reg(cpu, isa, "GS_OFFSET", val);
                            0
                        }
                        ARCH_GET_GS => {
                            if mmu
                                .write_int(
                                    Address::new(space, val),
                                    u128::from(cpu.seg_bases.gs_base),
                                    8,
                                    endian,
                                )
                                .is_err()
                            {
                                EFAULT
                            } else {
                                0
                            }
                        }
                        _ => EINVAL,
                    }
                }
                SysOp::ArmSetTls => {
                    let val = args[0];
                    cpu.seg_bases.tpidruro = val;
                    cpu.seg_bases.tpidrurw = val;
                    set_opt_reg(cpu, isa, "TPIDRURO", val);
                    set_opt_reg(cpu, isa, "TPIDRURW", val);
                    0
                }
                SysOp::Uname => {
                    let buf = args[0];
                    let mut uts = [0u8; 65 * 6];
                    write_cstr(&mut uts[0..65], "Linux");
                    write_cstr(&mut uts[65..130], "gondeli");
                    write_cstr(&mut uts[130..195], "6.8.0");
                    write_cstr(&mut uts[195..260], "#1 SMP");
                    let machine = match (ext, isa.arch) {
                        (Some(ext_abi), _) => {
                            ext_abi.uname_machine(endian == gndli_core::Endianness::Big)
                        }
                        (None, ArchId::X86_64) => "x86_64",
                        (None, ArchId::Aarch64) => "aarch64",
                        (None, ArchId::Arm | ArchId::Thumb) => "armv7l",
                        (None, ArchId::Riscv64) => "riscv64",
                        (None, _) => "unknown",
                    };
                    write_cstr(&mut uts[260..325], machine);
                    if mmu.write_bytes(Address::new(space, buf), &uts).is_err() {
                        EFAULT
                    } else {
                        0
                    }
                }
                SysOp::ClockGettime | SysOp::ClockGettime64 => {
                    let tp = args[1];
                    let field_sz = if matches!(op, SysOp::ClockGettime64) {
                        8
                    } else {
                        ptr_size
                    };
                    let total_ns = self.current_clock_ns(cpu.icount);
                    let secs = total_ns / 1_000_000_000;
                    let nsec = total_ns % 1_000_000_000;
                    let ok1 =
                        mmu.write_int(Address::new(space, tp), u128::from(secs), field_sz, endian);
                    let ok2 = mmu.write_int(
                        Address::new(space, tp + field_sz as u64),
                        u128::from(nsec),
                        field_sz,
                        endian,
                    );
                    if ok1.is_ok() && ok2.is_ok() {
                        0
                    } else {
                        EFAULT
                    }
                }
                SysOp::Gettimeofday => {
                    let tv = args[0];
                    if tv == 0 {
                        0
                    } else {
                        let total_ns = self.current_clock_ns(cpu.icount);
                        let secs = total_ns / 1_000_000_000;
                        let usec = (total_ns % 1_000_000_000) / 1_000;
                        let ok1 = mmu.write_int(
                            Address::new(space, tv),
                            u128::from(secs),
                            ptr_size,
                            endian,
                        );
                        let ok2 = mmu.write_int(
                            Address::new(space, tv + ptr_size as u64),
                            u128::from(usec),
                            ptr_size,
                            endian,
                        );
                        if ok1.is_ok() && ok2.is_ok() {
                            0
                        } else {
                            EFAULT
                        }
                    }
                }
                SysOp::Getrandom => {
                    let buf_addr = args[0];
                    let count = (args[1] as usize).min(1024 * 1024);
                    let mut tmp = vec![0u8; count];
                    self.next_rand_bytes(cpu.icount, &mut tmp, nondet)?;
                    if mmu
                        .write_bytes(Address::new(space, buf_addr), &tmp)
                        .is_err()
                    {
                        EFAULT
                    } else {
                        count as i64
                    }
                }
                SysOp::Prlimit64 => {
                    let old_limit = args[3];
                    if old_limit != 0 {
                        let mut raw = [0u8; 16];
                        let soft = 8u64 * 1024 * 1024;
                        let (soft_b, hard_b) = match endian {
                            gndli_core::Endianness::Little => {
                                (soft.to_le_bytes(), u64::MAX.to_le_bytes())
                            }
                            gndli_core::Endianness::Big => {
                                (soft.to_be_bytes(), u64::MAX.to_be_bytes())
                            }
                        };
                        raw[0..8].copy_from_slice(&soft_b);
                        raw[8..16].copy_from_slice(&hard_b);
                        if mmu
                            .write_bytes(Address::new(space, old_limit), &raw)
                            .is_err()
                        {
                            EFAULT
                        } else {
                            0
                        }
                    } else {
                        0
                    }
                }
                SysOp::Getpid => i64::from(self.pid),
                SysOp::Getppid => i64::from(self.ppid),
                SysOp::Gettid => i64::from(self.tid),
                SysOp::Getuid | SysOp::Geteuid => i64::from(self.uid),
                SysOp::Getgid | SysOp::Getegid => i64::from(self.gid),
                SysOp::Getpgrp | SysOp::Getpgid => i64::from(self.tty.pgrp),
                SysOp::Setpgid => {
                    let pgid = args[1] as u32;
                    self.tty.pgrp = if pgid == 0 { self.pid } else { pgid };
                    0
                }
                SysOp::Setsid => {
                    self.tty.pgrp = self.pid;
                    i64::from(self.pid)
                }
                SysOp::Umask => {
                    let prev = self.umask_val;
                    self.umask_val = (args[0] as u32) & 0o777;
                    i64::from(prev)
                }
                SysOp::Futex => {
                    let uaddr = args[0];
                    let op_raw = args[1];
                    if ThreadState::is_futex_wake(op_raw) {
                        self.threads.record_woken_futex_addr(uaddr);
                        self.notify_tsan_mutex_unlock(self.tid, uaddr);
                    }
                    match self.threads.handle_futex(
                        cpu,
                        mmu,
                        isa,
                        addr,
                        &args,
                        &mut self.tid,
                        &mut self.tid_address,
                    )? {
                        CoopStep::Return(v) => {
                            if v == EAGAIN && ThreadState::is_futex_wait(op_raw) {
                                let joined_child_tid =
                                    self.threads.exited_tid_addrs.get(&uaddr).copied();
                                let woken_futex_addr = (joined_child_tid.is_some()
                                    || self.threads.woken_futex_addrs.contains(&uaddr))
                                .then_some(uaddr);
                                if joined_child_tid.is_some() || woken_futex_addr.is_some() {
                                    self.sync_tsan_on_switch(SwitchSyncInfo {
                                        woken_futex_addr,
                                        joined_child_tid,
                                    });
                                }
                            }
                            v
                        }
                        CoopStep::Switched(sync) => {
                            self.sync_tsan_on_switch(sync);
                            return Ok(None);
                        }
                    }
                }
                SysOp::Clone => {
                    if (args[0] & (CLONE_VM | CLONE_THREAD)) == 0 {
                        self.handle_fork_proc(cpu, mmu, isa, addr)?
                    } else if self.procs.total_procs_spawned >= self.limits.max_procs {
                        crate::linux_user_threads::EAGAIN
                    } else {
                        match clone_tls_args(mmu, isa, &args) {
                            Err(e) => e,
                            Ok(cargs) => {
                                let parent_tid = self.tid;
                                let res = self
                                    .threads
                                    .handle_clone(cpu, mmu, isa, addr, &cargs, set_sp_reg)?;
                                if let Ok(child_tid) = u32::try_from(res)
                                    && child_tid > 0
                                {
                                    self.procs.total_procs_spawned =
                                        self.procs.total_procs_spawned.saturating_add(1);
                                    self.notify_tsan_thread_create(parent_tid, child_tid);
                                }
                                res
                            }
                        }
                    }
                }
                SysOp::Fork | SysOp::Vfork => self.handle_fork_proc(cpu, mmu, isa, addr)?,
                SysOp::Wait4 => {
                    let target_pid = args[0] as i32;
                    let wstatus_addr = args[1];
                    let options = args[2];
                    if let Some(zpid) = self.procs.find_zombie(self.pid, target_pid)
                        && let Some((_, zcode)) = self.procs.zombies.remove(&zpid)
                    {
                        match write_wait_status(mmu, space, isa, wstatus_addr, zcode) {
                            Ok(()) => i64::from(zpid),
                            Err(e) => e,
                        }
                    } else if let Some(cpid) = self.procs.find_child(self.pid, target_pid) {
                        if is_wnohang(options) {
                            0
                        } else if let Some(child) = self.procs.children.remove(&cpid) {
                            let parent = self.snapshot_proc(cpu, mmu);
                            self.procs.waiters.push((
                                parent,
                                WaitSpec {
                                    target_pid,
                                    wstatus_addr,
                                    wait_addr: addr,
                                },
                            ));
                            self.restore_proc(child, cpu, mmu);
                            return Ok(None);
                        } else {
                            echild()
                        }
                    } else {
                        echild()
                    }
                }
                SysOp::Waitid => {
                    let idtype = args[0];
                    let id = args[1] as i32;
                    let infop = args[2];
                    let options = args[3];
                    let target_pid = match idtype {
                        P_ALL => Some(-1),
                        P_PID => Some(id),
                        P_PGID => Some(0),
                        _ => None,
                    };
                    match target_pid {
                        None => EINVAL,
                        Some(target_pid) => {
                            if let Some(zpid) = self.procs.find_zombie(self.pid, target_pid)
                                && let Some((_, zcode)) = self.procs.zombies.remove(&zpid)
                            {
                                match write_waitid_siginfo(
                                    mmu, space, isa, infop, zpid, self.uid, zcode,
                                ) {
                                    Ok(()) => 0,
                                    Err(e) => e,
                                }
                            } else if self.procs.find_child(self.pid, target_pid).is_some() {
                                if is_wnohang(options) {
                                    0
                                } else if self.try_coop_yield_blocked(cpu, mmu, isa, addr)? {
                                    return Ok(None);
                                } else {
                                    echild()
                                }
                            } else {
                                echild()
                            }
                        }
                    }
                }
                SysOp::Execve => match read_execve_args(mmu, space, isa, &args) {
                    Err(e) => e,
                    Ok((path, argv, envp)) => {
                        match self.execute_execve(cpu, mmu, isa, path, argv, envp)? {
                            Some(err) => err,
                            None => return Ok(None),
                        }
                    }
                },
                SysOp::Execveat => {
                    let dirfd = args[0] as i32;
                    let flags = args[4];
                    match read_execve_ptrs(mmu, space, isa, args[1], args[2], args[3]) {
                        Err(e) => e,
                        Ok((raw_path, argv, envp)) => {
                            let resolved_path = if flags & AT_EMPTY_PATH != 0 && raw_path.is_empty()
                            {
                                match self.fs.files.get(&dirfd) {
                                    Some(f) => Ok(f.guest_path.clone()),
                                    None => Err(EBADF),
                                }
                            } else {
                                self.guest_abs_path(dirfd, &raw_path)
                            };
                            match resolved_path {
                                Err(e) => e,
                                Ok(abs_path) => match self
                                    .execute_execve(cpu, mmu, isa, abs_path, argv, envp)?
                                {
                                    Some(err) => err,
                                    None => return Ok(None),
                                },
                            }
                        }
                    }
                }
                SysOp::Kill => {
                    let sig = args[1];
                    if let Some(exit_code) = self.handle_signal_delivery(sig, cpu, mmu, isa)? {
                        return Ok(Some(exit_code));
                    }
                    0
                }
                SysOp::Tgkill => {
                    let sig = args[2];
                    if let Some(exit_code) = self.handle_signal_delivery(sig, cpu, mmu, isa)? {
                        return Ok(Some(exit_code));
                    }
                    0
                }
                SysOp::Cacheflush => 0,
                SysOp::Rseq | SysOp::Unknown => ENOSYS,
                other => self
                    .handle_fs_syscall(other, mmu, isa, &args, cpu.icount)
                    .unwrap_or(ENOSYS),
            }
        };

        if let Some(ref ev) = hook_event {
            if self.syscall_hook.is_some()
                && let Some(new_ret) = self.syscall_hook.on_exit(ev, ret, cpu, mmu, isa)
            {
                ret = new_ret;
                overridden = true;
            }
            self.record_trace_if_enabled(ev, ret, overridden);
        }

        if let Some(bus) = &self.vmi {
            bus.publish(&VmiEvent::GuestSyscall(VmiGuestSyscall {
                pid: self.pid,
                tid: self.tid,
                pc: addr.offset,
                num: raw_num,
                args,
                ret: Some(ret),
            }));
        }
        if let Some(ext_abi) = ext {
            write_ext_ret(cpu, isa, ext_abi, ret, addr)?;
        } else if !cpu.write_varnode_u64_le(ret_vn, ret as u64) {
            write_syscall_ret(cpu, isa, ret, addr)?;
        }
        Ok(None)
    }
}

/// Normalize ARM32 `send`/`recv` (4 args) into `sendto`/`recvfrom` (6 args with zeroed peer).
fn normalize_arm_send_recv(op: SysOp, args: &mut [u64; 6]) -> SysOp {
    match op {
        SysOp::Send => {
            args[4] = 0;
            args[5] = 0;
            SysOp::Sendto
        }
        SysOp::Recv => {
            args[4] = 0;
            args[5] = 0;
            SysOp::Recvfrom
        }
        other => other,
    }
}

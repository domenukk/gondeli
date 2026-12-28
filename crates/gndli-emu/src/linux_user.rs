//! Clean-room `qemu-user`-style Linux user-mode ABI shim (`x86_64`, `aarch64`, `arm`,
//! `riscv64`, plus the i386, MIPS O32/N64, PPC64, and LoongArch64 tables in
//! [`crate::linux_abi_ext`]).
//!
//! Captures `stdout`/`stderr` deterministically (optionally streaming them live), is hermetic
//! by default (100% `wasm32-unknown-unknown`-compatible), can opt into a confined host
//! `--sysroot` for dynamically linked guests, and integrates with [`NondetSource`] for TTD.

use std::sync::{Arc, Mutex};

use gndli_core::{Address, ArchId, FastSet, new_fast_set};
use gndli_sleigh::IsaInfo;

use crate::elf_interp::{BRK_GAP, EXEC_STACK_HEADROOM};
use crate::error::EmuExit;
use crate::linux_abi_ext::ExtLinuxAbi;
use crate::linux_user_config::{HostFsMode, StdioHooks};
use crate::linux_user_fs::GuestFs;
use crate::linux_user_io::{clone_tls_args, rlim_infinity};
use crate::linux_user_proc::{
    CachedSyscallAbi, ProcState, WaitSpec, echild, is_wnohang, load_exec_elf, read_execve_args,
    read_syscall_abi_cached, reset_cpu_for_exec, set_sp_reg, write_wait_status,
};
pub use crate::linux_user_stack::{
    AT_BASE, AT_CLKTCK, AT_EGID, AT_ENTRY, AT_EUID, AT_EXECFN, AT_FLAGS, AT_GID, AT_HWCAP, AT_NULL,
    AT_PAGESZ, AT_PHDR, AT_PHENT, AT_PHNUM, AT_RANDOM, AT_SECURE, AT_UID, DEFAULT_BRK_BASE,
    DEFAULT_MMAP_BASE, DEFAULT_STACK_TOP, set_tls_pointer,
};
use crate::linux_user_stack::{align_up, set_opt_reg, write_cstr};
use crate::linux_user_threads::{
    CLONE_THREAD, CLONE_VM, CoopStep, EAGAIN, HIGH_MMAP_BASE_64, ReservationSet, SwitchSyncInfo,
    ThreadState, handle_sched_getaffinity, write_ext_ret, write_ret as write_syscall_ret,
};
use crate::mem::{PAGE_SIZE, SoftMmu};
use crate::overlay_handlers::{NondetSource, SyscallHandler, SyscallKind, splitmix64};
use crate::state::CpuState;
use crate::user_sanitizers::UserSanitizerSuite;
use crate::vmi::{VmiBus, VmiEvent, VmiGuestSyscall};

// POSIX errno constants (returned negated).
pub(crate) const EBADF: i64 = -9;
pub(crate) const EFAULT: i64 = -14;
pub(crate) const EINVAL: i64 = -22;
const ENOTTY: i64 = -25;
const ENOSYS: i64 = -38;
/// Linux `SIGURG` (Go async preemption signal; benign under `tgkill`).
const SIGURG: u64 = 23;
/// `128 + signo` shell-style exit code base for fatal signals.
const SIGNAL_EXIT_BASE: i32 = 128;

// x86-64 arch_prctl subcodes.
const ARCH_SET_GS: u64 = 0x1001;
const ARCH_SET_FS: u64 = 0x1002;
const ARCH_GET_FS: u64 = 0x1003;
const ARCH_GET_GS: u64 = 0x1004;

/// Deterministic minimal Linux user-mode execution environment.
#[derive(Clone, Debug)]
pub struct LinuxUserEnv {
    pub(crate) stdin: Vec<u8>,
    pub(crate) stdin_pos: usize,
    pub(crate) stdout: Vec<u8>,
    pub(crate) stderr: Vec<u8>,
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
    pub(crate) next_fd: i32,
    pub(crate) epoll_fds: FastSet<i32>,
    pub(crate) pipe_fds: FastSet<i32>,
    pub(crate) threads: ThreadState,
    pub(crate) procs: ProcState,
    pub(crate) page_size: u64,
    pub(crate) secure: bool,
    pub(crate) vmi: Option<VmiBus>,
    pub(crate) user_sanitizers: Option<Arc<Mutex<UserSanitizerSuite>>>,
    pub(crate) exit_code: Option<i32>,
    pub(crate) fs: GuestFs,
    pub(crate) host_fs_mode: HostFsMode,
    pub(crate) stdio: StdioHooks,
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
            next_fd: 3,
            epoll_fds: new_fast_set(),
            pipe_fds: new_fast_set(),
            threads: ThreadState::new(1000),
            procs: ProcState::new(1000),
            page_size: PAGE_SIZE as u64,
            secure: false,
            vmi: None,
            user_sanitizers: None,
            exit_code: None,
            fs: GuestFs::default(),
            host_fs_mode: HostFsMode::HermeticOnly,
            stdio: StdioHooks::default(),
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
    /// Unregistered paths fail closed with `ENOENT` (zero host filesystem access).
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

    /// Attach or detach a shared [`UserSanitizerSuite`] so cooperative thread switches, `clone`,
    /// `exit` (`clear_child_tid`), and `futex` syscalls synchronize `active_tid` and `Tsan4B`
    /// happens-before edges.
    pub fn set_user_sanitizers(&mut self, suite: Option<Arc<Mutex<UserSanitizerSuite>>>) {
        if let Some(ref shared) = suite
            && let Ok(mut guard) = shared.lock()
        {
            guard.active_tid = self.tid;
        }
        self.user_sanitizers = suite;
    }

    fn sync_tsan_on_switch(&self, sync: SwitchSyncInfo) {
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
}

/// Canonical Linux syscall normalized across every supported user ABI.
#[derive(Clone, Copy, Debug)]
pub(crate) enum SysOp {
    Exit,
    ExitGroup,
    Read,
    Write,
    Writev,
    Close,
    Lseek,
    Poll,
    Ppoll,
    Fstat,
    Fstat64,
    Newfstatat,
    Fstatat64,
    Statx,
    Ugetrlimit,
    RiscvHwprobe,
    Ioctl,
    Fcntl,
    Brk,
    Mmap,
    Mmap2,
    Munmap,
    Mprotect,
    Madvise,
    SetTidAddress,
    SetRobustList,
    ArchPrctl,
    ArmSetTls,
    Uname,
    ClockGettime,
    ClockGettime64,
    Getrandom,
    Prlimit64,
    Getpid,
    Getppid,
    Gettid,
    Getuid,
    Geteuid,
    Getgid,
    Getegid,
    Futex,
    Clone,
    Fork,
    Vfork,
    Execve,
    Wait4,
    RtSigaction,
    RtSigprocmask,
    RtSigreturn,
    Sigaltstack,
    SchedGetaffinity,
    SchedYield,
    Nanosleep,
    EpollCreate1,
    EpollCtl,
    EpollWait,
    Pipe,
    Pipe2,
    Cacheflush,
    Prctl,
    Rseq,
    Openat,
    Readlinkat,
    Access,
    Tgkill,
    Open,
    Stat,
    Lstat,
    Stat64,
    Lstat64,
    Pread64,
    Faccessat,
    Faccessat2,
    Getdents64,
    Readlink,
    SetThreadArea,
    Getcwd,
    Dup,
    Dup3,
    Llseek,
    OldMmap,
    Unknown,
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
        let resolved = read_syscall_abi_cached(&mut self.abi_cache, cpu, mmu, isa, addr)?;
        let (ret_vn, ext) = (resolved.ret_vn, resolved.ext);
        let abi = &resolved.abi;
        let op = match ext {
            Some(ext_abi) => ext_abi.decode(abi.num),
            None => crate::linux_user_helpers::decode_syscall_num(isa.arch, abi.num),
        };
        if resolved.stack_fault {
            write_syscall_ret(cpu, isa, EFAULT, addr)?;
            return Ok(None);
        }
        let space = isa.default_space;
        let ptr_size: usize = if isa.addr_bits <= 32 { 4 } else { 8 };
        let endian = isa.endian;

        let ret: i64 = match op {
            SysOp::Exit => {
                let code = abi.args[0] as i32;
                let exiting_tid = self.tid;
                if self.tid_address != 0 {
                    let _ok = mmu.write_int(Address::new(space, self.tid_address), 0, 4, endian);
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
                return self.finish_proc_exit(code, cpu, mmu, isa);
            }
            SysOp::ExitGroup => {
                let code = abi.args[0] as i32;
                return self.finish_proc_exit(code, cpu, mmu, isa);
            }
            SysOp::Write => {
                self.handle_write(mmu, space, abi.args[0] as i32, abi.args[1], abi.args[2])
            }
            SysOp::Writev => self.handle_writev(
                mmu,
                space,
                ptr_size,
                endian,
                abi.args[0] as i32,
                abi.args[1],
                abi.args[2],
            ),
            SysOp::Read => {
                self.handle_read(mmu, space, abi.args[0] as i32, abi.args[1], abi.args[2])
            }
            SysOp::Brk => self.handle_brk(mmu, space, abi.args[0]),
            SysOp::Mmap | SysOp::Mmap2 | SysOp::OldMmap => {
                self.dispatch_mmap(op, mmu, isa, &abi.args)
            }
            SysOp::Munmap => crate::linux_user_helpers::handle_munmap(
                mmu,
                space,
                abi.args[0],
                abi.args[1],
                &mut self.reserved,
            ),
            SysOp::Mprotect => crate::linux_user_helpers::handle_mprotect(
                mmu,
                space,
                abi.args[0],
                abi.args[1],
                abi.args[2],
                &mut self.reserved,
            ),
            SysOp::Close => {
                let fd = abi.args[0] as i32;
                self.guest_file_close(fd);
                let _e = self.epoll_fds.remove(&fd);
                let _p = self.pipe_fds.remove(&fd);
                self.procs.close_pipe_fd(fd);
                0
            }
            SysOp::Madvise | SysOp::Prctl => 0,
            SysOp::RtSigaction => self.threads.handle_rt_sigaction(mmu, isa, &abi.args),
            SysOp::RtSigprocmask => self.threads.handle_rt_sigprocmask(mmu, isa, &abi.args),
            SysOp::Sigaltstack => self.threads.handle_sigaltstack(mmu, isa, &abi.args),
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
                handle_sched_getaffinity(mmu, space, abi.args[1], abi.args[2], ptr_size, endian)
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
            SysOp::EpollCreate1 => {
                let fd = self.next_fd;
                self.next_fd = self.next_fd.saturating_add(1);
                let _ins = self.epoll_fds.insert(fd);
                i64::from(fd)
            }
            SysOp::EpollCtl => {
                let fd = abi.args[0] as i32;
                if self.epoll_fds.contains(&fd) {
                    0
                } else {
                    EBADF
                }
            }
            SysOp::EpollWait => {
                let fd = abi.args[0] as i32;
                if !self.epoll_fds.contains(&fd) {
                    EBADF
                } else {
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
            }
            SysOp::Pipe if matches!(ext, Some(ExtLinuxAbi::MipsO32 | ExtLinuxAbi::MipsN64)) => {
                self.handle_pipe_in_regs(cpu, isa, addr)?
            }
            SysOp::Pipe | SysOp::Pipe2 => self.handle_pipe(mmu, space, endian, abi.args[0]),
            SysOp::Open
            | SysOp::Openat
            | SysOp::Stat
            | SysOp::Lstat
            | SysOp::Stat64
            | SysOp::Lstat64
            | SysOp::Newfstatat
            | SysOp::Fstatat64
            | SysOp::Fstat
            | SysOp::Fstat64
            | SysOp::Statx
            | SysOp::Pread64
            | SysOp::Lseek
            | SysOp::Llseek
            | SysOp::Access
            | SysOp::Faccessat
            | SysOp::Faccessat2
            | SysOp::Readlink
            | SysOp::Readlinkat
            | SysOp::Getdents64
            | SysOp::Getcwd
            | SysOp::Dup
            | SysOp::Dup3 => self
                .handle_fs_syscall(op, mmu, isa, &abi.args)
                .unwrap_or(ENOSYS),
            SysOp::SetThreadArea => self.handle_set_thread_area(cpu, mmu, isa, abi.args[0]),
            SysOp::Ioctl => ENOTTY,
            SysOp::Fcntl => {
                crate::linux_user_helpers::handle_fcntl(abi.args[0] as i32, abi.args[1])
            }
            SysOp::Poll | SysOp::Ppoll => {
                crate::linux_user_helpers::handle_poll(mmu, space, endian, abi.args[0], abi.args[1])
            }
            SysOp::Ugetrlimit => crate::linux_user_helpers::handle_ugetrlimit(
                mmu,
                space,
                endian,
                abi.args[1],
                ptr_size,
                rlim_infinity(isa, ext),
            ),
            SysOp::RiscvHwprobe => crate::linux_user_helpers::handle_riscv_hwprobe(
                mmu,
                space,
                endian,
                abi.args[0],
                abi.args[1],
            ),
            SysOp::SetTidAddress => {
                self.tid_address = abi.args[0];
                i64::from(self.tid)
            }
            SysOp::SetRobustList => {
                self.robust_list = abi.args[0];
                0
            }
            SysOp::ArchPrctl => {
                let code = abi.args[0];
                let val = abi.args[1];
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
                let val = abi.args[0];
                cpu.seg_bases.tpidruro = val;
                cpu.seg_bases.tpidrurw = val;
                set_opt_reg(cpu, isa, "TPIDRURO", val);
                set_opt_reg(cpu, isa, "TPIDRURW", val);
                0
            }
            SysOp::Uname => {
                let buf = abi.args[0];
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
                let tp = abi.args[1];
                let field_sz = if matches!(op, SysOp::ClockGettime64) {
                    8
                } else {
                    ptr_size
                };
                // Deterministic virtual clock derived solely from `icount` (1 ns per insn).
                let total_ns = cpu.icount;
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
            SysOp::Getrandom => {
                let buf_addr = abi.args[0];
                let count = (abi.args[1] as usize).min(1024 * 1024);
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
                let old_limit = abi.args[3];
                if old_limit != 0 {
                    // Report soft = 8 MiB stack / default, hard = RLIM_INFINITY.
                    let mut raw = [0u8; 16];
                    let soft = 8u64 * 1024 * 1024;
                    let (soft_b, hard_b) = match endian {
                        gndli_core::Endianness::Little => {
                            (soft.to_le_bytes(), u64::MAX.to_le_bytes())
                        }
                        gndli_core::Endianness::Big => (soft.to_be_bytes(), u64::MAX.to_be_bytes()),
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
            SysOp::Futex => {
                let uaddr = abi.args[0];
                let op_raw = abi.args[1];
                if ThreadState::is_futex_wake(op_raw) {
                    self.threads.record_woken_futex_addr(uaddr);
                    self.notify_tsan_mutex_unlock(self.tid, uaddr);
                }
                match self.threads.handle_futex(
                    cpu,
                    mmu,
                    isa,
                    addr,
                    &abi.args,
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
                if (abi.args[0] & (CLONE_VM | CLONE_THREAD)) == 0 {
                    self.handle_fork_proc(cpu, mmu, isa, addr)?
                } else {
                    match clone_tls_args(mmu, isa, &abi.args) {
                        Err(e) => e,
                        Ok(args) => {
                            let parent_tid = self.tid;
                            let res = self
                                .threads
                                .handle_clone(cpu, mmu, isa, addr, &args, set_sp_reg)?;
                            if let Ok(child_tid) = u32::try_from(res)
                                && child_tid > 0
                            {
                                self.notify_tsan_thread_create(parent_tid, child_tid);
                            }
                            res
                        }
                    }
                }
            }
            SysOp::Fork | SysOp::Vfork => self.handle_fork_proc(cpu, mmu, isa, addr)?,
            SysOp::Wait4 => {
                let target_pid = abi.args[0] as i32;
                let wstatus_addr = abi.args[1];
                let options = abi.args[2];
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
            SysOp::Execve => match read_execve_args(mmu, space, isa, &abi.args) {
                Err(e) => e,
                Ok((path, argv, envp)) => {
                    let image = match self.resolve_exec_image(&path) {
                        Ok(image) => image,
                        Err(e) => {
                            write_syscall_ret(cpu, isa, e, addr)?;
                            return Ok(None);
                        }
                    };
                    let interp = match self.resolve_exec_interp(&image) {
                        Ok(interp) => interp,
                        Err(e) => {
                            write_syscall_ret(cpu, isa, e, addr)?;
                            return Ok(None);
                        }
                    };
                    let prev_mem = mmu.snapshot();
                    let prev_cpu = cpu.clone();
                    match load_exec_elf(&image, interp.as_deref(), mmu, space, isa) {
                        Err(e) => e,
                        Ok(loaded) => {
                            if let Err(e) = reset_cpu_for_exec(cpu, isa, &loaded) {
                                *cpu = prev_cpu;
                                mmu.restore(&prev_mem);
                                write_syscall_ret(cpu, isa, e, addr)?;
                                return Ok(None);
                            }
                            let argv_owned = if argv.is_empty() { vec![path] } else { argv };
                            let argv_refs: Vec<&str> =
                                argv_owned.iter().map(String::as_str).collect();
                            let envp_refs: Vec<&str> = envp.iter().map(String::as_str).collect();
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
                                EFAULT
                            } else {
                                self.set_brk_base(loaded.max_end.saturating_add(BRK_GAP));
                                self.mmap_next = loaded.mmap_floor;
                                self.mmap_high_next = HIGH_MMAP_BASE_64;
                                self.reserved = ReservationSet::default();
                                self.tid_address = 0;
                                self.robust_list = 0;
                                self.tid = self.pid;
                                self.threads = ThreadState::new(self.tid);
                                self.sync_tsan_on_switch(SwitchSyncInfo::default());
                                self.procs.children.clear();
                                self.epoll_fds.clear();
                                return Ok(None);
                            }
                        }
                    }
                }
            },
            SysOp::Cacheflush => 0,
            SysOp::Rseq | SysOp::Unknown => ENOSYS,
            SysOp::Tgkill => {
                let sig = abi.args[2];
                // Probe (`0`), `SIGURG` (Go async preemption), or `SIG_IGN` (`1`) are benign.
                if sig == 0
                    || sig == SIGURG
                    || self.threads.handler_addr(sig, ptr_size, endian) == 1
                {
                    0
                } else {
                    let code = SIGNAL_EXIT_BASE + (sig as i32);
                    return self.finish_proc_exit(code, cpu, mmu, isa);
                }
            }
        };

        if let Some(bus) = &self.vmi {
            bus.publish(&VmiEvent::GuestSyscall(VmiGuestSyscall {
                pid: self.pid,
                tid: self.tid,
                pc: addr.offset,
                num: abi.num,
                args: abi.args,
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

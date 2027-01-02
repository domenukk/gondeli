//! Deterministic cooperative multi-process (`fork`/`vfork`/`execve`/`wait4`) and in-memory
//! pipe support for [`crate::linux_user::LinuxUserEnv`].
//!
//! Strictly `#![forbid(unsafe_code)]`, `wasm32`-clean, and fail-closed on `execve` (only images
//! explicitly registered via [`crate::linux_user::LinuxUserEnv::register_exec_image`] can be
//! executed; zero host filesystem access).

use std::collections::{BTreeMap, VecDeque};

use gndli_core::{Address, AddressSpaceId, ArchId, FastMap, FastSet, new_fast_map};
use gndli_sleigh::IsaInfo;

use crate::elf_interp::{
    BRK_GAP, EXEC_STACK_SIZE, ElfLoadPlan, EntryRegs, INTERP_BRK_HEADROOM, MIN_BRK_FLOOR,
    apply_elf_plan, interp_slot, main_load_bias, plan_elf_image, reset_cpu_for_entry,
    resolve_entry, validate_elf_for_isa,
};
use crate::error::EmuExit;
use crate::linux_abi_ext::ExtLinuxAbi;
use crate::linux_user::{DEFAULT_MMAP_BASE, DEFAULT_STACK_TOP};
use crate::linux_user_fd::StdioStream;
use crate::linux_user_fs::GuestFile;
use crate::linux_user_mmap::SharedMapping;
use crate::linux_user_net::{POLLHUP, POLLIN, POLLOUT, poll::EpollInstance};
use crate::linux_user_special_fds::SpecialFd;
use crate::linux_user_threads::{ReservationSet, ThreadState, syscall_insn_len, write_ret};
use crate::mem::{MemSnapshot, PAGE_SIZE, PagePerm, SoftMmu};
use crate::state::CpuState;

const ECHILD: i64 = -10;
const EFAULT: i64 = -14;
const ENOMEM: i64 = -12;
const WNOHANG: u64 = 1;
const MAX_CSTR: usize = 4_096;
const MAX_VEC: usize = 256;
const MAX_PIPE_BYTES: usize = 4 * 1024 * 1024;
const SYSCALL_ARG_COUNT: usize = 6;
/// Maximum length of a `#!` shebang first line (`BINPRM_BUF_SIZE` = 256).
const MAX_SHEBANG_LINE: usize = 256;
/// `SIGCHLD` number written into `siginfo_t.si_signo` by `waitid`.
const SIGCHLD: u32 = 17;
/// `CLD_EXITED` code written into `siginfo_t.si_code` by `waitid`.
const CLD_EXITED: u32 = 1;
/// Size of Linux `siginfo_t` (`128` bytes).
const SIGINFO_SIZE: usize = 128;

#[derive(Clone, Debug)]
pub(crate) struct ProcContext {
    pub pid: u32,
    pub ppid: u32,
    pub tid: u32,
    pub tid_address: u64,
    pub robust_list: u64,
    pub brk_base: u64,
    pub brk_cur: u64,
    pub mmap_next: u64,
    pub mmap_high_next: u64,
    pub reserved: ReservationSet,
    pub threads: ThreadState,
    pub cpu: CpuState,
    pub mem: MemSnapshot,
    pub pipe_ends: FastMap<i32, PipeEnd>,
    pub files: BTreeMap<i32, GuestFile>,
    pub stdio_open: [bool; 3],
    pub stdio_aliases: BTreeMap<i32, StdioStream>,
    pub fd_cloexec: FastSet<i32>,
    pub fd_nonblock: FastSet<i32>,
    pub cwd: String,
    pub epolls: BTreeMap<i32, EpollInstance>,
    pub special_fds: BTreeMap<i32, SpecialFd>,
    pub shared_maps: Vec<SharedMapping>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct WaitSpec {
    pub target_pid: i32,
    pub wstatus_addr: u64,
    pub wait_addr: Address,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PipeEnd {
    Read(i32),
    Write(i32),
}

#[derive(Clone, Debug)]
pub(crate) struct ProcState {
    pub next_pid: u32,
    pub next_pipe_id: i32,
    pub total_procs_spawned: usize,
    pub children: FastMap<u32, ProcContext>,
    pub blocked_procs: VecDeque<ProcContext>,
    pub zombies: BTreeMap<u32, (u32, i32)>,
    pub waiters: Vec<(ProcContext, WaitSpec)>,
    pub exec_images: FastMap<String, Vec<u8>>,
    pub pipe_ends: FastMap<i32, PipeEnd>,
    pub pipe_bufs: FastMap<i32, VecDeque<u8>>,
    pub pipe_writers: FastMap<i32, usize>,
}

impl Default for ProcState {
    fn default() -> Self {
        Self {
            next_pid: 0,
            next_pipe_id: 0,
            total_procs_spawned: 1,
            children: new_fast_map(),
            blocked_procs: VecDeque::new(),
            zombies: BTreeMap::new(),
            waiters: Vec::new(),
            exec_images: new_fast_map(),
            pipe_ends: new_fast_map(),
            pipe_bufs: new_fast_map(),
            pipe_writers: new_fast_map(),
        }
    }
}

impl ProcState {
    pub fn new(initial_pid: u32) -> Self {
        Self {
            next_pid: initial_pid.saturating_add(1),
            next_pipe_id: 1,
            ..Self::default()
        }
    }

    pub fn alloc_pipe(&mut self, rfd: i32, wfd: i32) {
        let id = self.next_pipe_id;
        self.next_pipe_id = self.next_pipe_id.saturating_add(1);
        let _r = self.pipe_ends.insert(rfd, PipeEnd::Read(id));
        let _w = self.pipe_ends.insert(wfd, PipeEnd::Write(id));
        let _b = self.pipe_bufs.insert(id, VecDeque::new());
        let _c = self.pipe_writers.insert(id, 1);
    }

    pub fn has_write_pipe(&self, fd: i32) -> bool {
        matches!(self.pipe_ends.get(&fd), Some(PipeEnd::Write(_)))
    }

    pub fn write_pipe(&mut self, fd: i32, data: &[u8]) -> Option<usize> {
        let PipeEnd::Write(id) = self.pipe_ends.get(&fd).copied()? else {
            return None;
        };
        let buf = self.pipe_bufs.entry(id).or_default();
        let avail = MAX_PIPE_BYTES.saturating_sub(buf.len());
        let take = data.len().min(avail);
        buf.extend(&data[..take]);
        Some(take)
    }

    pub fn peek_pipe(&self, fd: i32, count: usize) -> Option<Vec<u8>> {
        let PipeEnd::Read(id) = self.pipe_ends.get(&fd).copied()? else {
            return None;
        };
        let buf = self.pipe_bufs.get(&id)?;
        let take = count.min(buf.len());
        Some(buf.iter().take(take).copied().collect())
    }

    pub fn consume_pipe(&mut self, fd: i32, count: usize) {
        if let Some(PipeEnd::Read(id)) = self.pipe_ends.get(&fd).copied()
            && let Some(buf) = self.pipe_bufs.get_mut(&id)
        {
            for _ in 0..count.min(buf.len()) {
                let _popped = buf.pop_front();
            }
        }
    }

    pub fn on_fork(&mut self) {
        for &end in self.pipe_ends.values() {
            if let PipeEnd::Write(id) = end
                && let Some(cnt) = self.pipe_writers.get_mut(&id)
            {
                *cnt = cnt.saturating_add(1);
            }
        }
    }

    pub fn close_pipe_fd(&mut self, fd: i32) {
        if let Some(PipeEnd::Write(id)) = self.pipe_ends.get(&fd).copied()
            && let Some(cnt) = self.pipe_writers.get_mut(&id)
        {
            *cnt = cnt.saturating_sub(1);
        }
        let _rem = self.pipe_ends.remove(&fd);
    }

    pub fn dup_pipe_fd(&mut self, old_fd: i32, new_fd: i32) -> bool {
        let Some(end) = self.pipe_ends.get(&old_fd).copied() else {
            return false;
        };
        if let PipeEnd::Write(id) = end
            && let Some(cnt) = self.pipe_writers.get_mut(&id)
        {
            *cnt = cnt.saturating_add(1);
        }
        let _prev = self.pipe_ends.insert(new_fd, end);
        true
    }

    pub fn pipe_has_writers(&self, fd: i32) -> bool {
        let Some(PipeEnd::Read(id)) = self.pipe_ends.get(&fd).copied() else {
            return false;
        };
        self.pipe_writers.get(&id).copied().unwrap_or(0) > 0
    }

    pub fn pipe_readable_bytes(&self, fd: i32) -> Option<usize> {
        let PipeEnd::Read(id) = self.pipe_ends.get(&fd).copied()? else {
            return None;
        };
        Some(self.pipe_bufs.get(&id).map_or(0, VecDeque::len))
    }

    pub fn pipe_readiness(&self, fd: i32) -> Option<u32> {
        match self.pipe_ends.get(&fd).copied()? {
            PipeEnd::Read(id) => {
                let mut bits = 0u32;
                if self.pipe_bufs.get(&id).is_some_and(|b| !b.is_empty()) {
                    bits |= POLLIN;
                }
                if self.pipe_writers.get(&id).copied().unwrap_or(0) == 0 {
                    bits |= POLLHUP;
                }
                Some(bits)
            }
            PipeEnd::Write(id) => {
                let len = self.pipe_bufs.get(&id).map_or(0, VecDeque::len);
                Some(if len < MAX_PIPE_BYTES { POLLOUT } else { 0 })
            }
        }
    }

    pub fn pop_next_runnable_proc(&mut self) -> Option<ProcContext> {
        if let Some(cpid) = self.children.keys().copied().min()
            && let Some(child) = self.children.remove(&cpid)
        {
            return Some(child);
        }
        self.blocked_procs.pop_front()
    }

    pub fn alloc_child_pid(&mut self) -> u32 {
        let pid = self.next_pid;
        self.next_pid = self.next_pid.saturating_add(1).max(1001);
        pid
    }

    pub fn find_zombie(&self, parent_pid: u32, target_pid: i32) -> Option<u32> {
        for (&zpid, &(ppid, _)) in &self.zombies {
            if ppid != parent_pid {
                continue;
            }
            if target_pid == -1 || target_pid == 0 || zpid as i32 == target_pid {
                return Some(zpid);
            }
        }
        None
    }

    pub fn find_child(&self, parent_pid: u32, target_pid: i32) -> Option<u32> {
        self.children
            .iter()
            .filter(|&(&cpid, proc_ctx)| {
                proc_ctx.ppid == parent_pid
                    && (target_pid == -1 || target_pid == 0 || cpid as i32 == target_pid)
            })
            .map(|(&cpid, _)| cpid)
            .min()
    }
}

/// Snapshot current CPU/MMU into a child [`ProcContext`] returning `0` after `addr`.
pub(crate) fn build_fork_child(
    mut child: ProcContext,
    isa: &IsaInfo,
    addr: Address,
) -> Result<ProcContext, EmuExit> {
    child.cpu.pc = Address::new(
        addr.space,
        addr.offset.wrapping_add(syscall_insn_len(isa, &child.cpu)),
    );
    child.cpu.sync_pc_to_reg();
    write_ret(&mut child.cpu, isa, 0, addr)?;
    Ok(child)
}

/// Prepare `cpu` to resume after a syscall with return value `ret`.
pub(crate) fn finish_resumed_syscall(
    cpu: &mut CpuState,
    isa: &IsaInfo,
    addr: Address,
    ret: i64,
) -> Result<(), EmuExit> {
    cpu.pc = Address::new(
        addr.space,
        addr.offset.wrapping_add(syscall_insn_len(isa, cpu)),
    );
    cpu.sync_pc_to_reg();
    write_ret(cpu, isa, ret, addr)
}

/// Wait4 exit-status helper (`(code & 0xff) << 8`).
pub(crate) fn write_wait_status(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    isa: &IsaInfo,
    wstatus_addr: u64,
    exit_code: i32,
) -> Result<(), i64> {
    if wstatus_addr == 0 {
        return Ok(());
    }
    let status = u128::from(((exit_code as u32) & 0xff) << 8);
    mmu.write_int(Address::new(space, wstatus_addr), status, 4, isa.endian)
        .map_err(|_| EFAULT)
}

/// Returns `true` when `options` sets `WNOHANG`.
#[inline]
pub(crate) const fn is_wnohang(options: u64) -> bool {
    (options & WNOHANG) != 0
}

pub(crate) const fn echild() -> i64 {
    ECHILD
}

/// Write a Linux `siginfo_t` for `waitid` describing an exited child (`CLD_EXITED`).
pub(crate) fn write_waitid_siginfo(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    isa: &IsaInfo,
    infop: u64,
    pid: u32,
    uid: u32,
    exit_code: i32,
) -> Result<(), i64> {
    if infop == 0 {
        return Ok(());
    }
    let mut raw = [0u8; SIGINFO_SIZE];
    let put32 = |dst: &mut [u8], val: u32| {
        let b = match isa.endian {
            gndli_core::Endianness::Little => val.to_le_bytes(),
            gndli_core::Endianness::Big => val.to_be_bytes(),
        };
        dst.copy_from_slice(&b);
    };
    put32(&mut raw[0..4], SIGCHLD);
    put32(&mut raw[8..12], CLD_EXITED);
    // On 64-bit Linux `siginfo_t._sifields._sigchld` starts at offset 16 (32-bit at 12).
    let chld_off = if isa.addr_bits <= 32 {
        12usize
    } else {
        16usize
    };
    put32(&mut raw[chld_off..chld_off + 4], pid);
    put32(&mut raw[chld_off + 4..chld_off + 8], uid);
    put32(
        &mut raw[chld_off + 8..chld_off + 12],
        (exit_code as u32) & 0xff,
    );
    mmu.write_bytes(Address::new(space, infop), &raw)
        .map_err(|_fault| EFAULT)
}

/// Return `true` when `bytes` begins with a POSIX `#!` shebang script marker.
#[must_use]
pub fn is_shebang_script(bytes: &[u8]) -> bool {
    bytes.len() >= 2 && bytes[0] == b'#' && bytes[1] == b'!'
}

/// Parse a `#!interpreter [optional-arg]` line into `(interpreter_path, optional_arg)`.
#[must_use]
pub fn parse_shebang(bytes: &[u8]) -> Option<(String, Option<String>)> {
    if !is_shebang_script(bytes) {
        return None;
    }
    let tail = &bytes[2..bytes.len().min(MAX_SHEBANG_LINE)];
    let line_end = tail
        .iter()
        .position(|&b| b == b'\n' || b == 0)
        .unwrap_or(tail.len());
    let Ok(raw_str) = std::str::from_utf8(&tail[..line_end]) else {
        return None;
    };
    let line = raw_str.trim_end_matches('\r').trim();
    if line.is_empty() {
        return None;
    }
    match line.find([' ', '\t']) {
        Some(idx) => {
            let interp = line[..idx].trim();
            let arg = line[idx..].trim();
            if interp.is_empty() {
                None
            } else if arg.is_empty() {
                Some((interp.to_string(), None))
            } else {
                Some((interp.to_string(), Some(arg.to_string())))
            }
        }
        None => Some((line.to_string(), None)),
    }
}

/// Read `(pathname, argv, envp)` from guest memory for `execve` / `execveat`.
pub(crate) fn read_execve_args(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    isa: &IsaInfo,
    args: &[u64; 6],
) -> Result<(String, Vec<String>, Vec<String>), i64> {
    read_execve_ptrs(mmu, space, isa, args[0], args[1], args[2])
}

/// Read `(pathname, argv, envp)` from arbitrary guest pointers (`execve` or `execveat`).
pub(crate) fn read_execve_ptrs(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    isa: &IsaInfo,
    path_ptr: u64,
    argv_ptr: u64,
    envp_ptr: u64,
) -> Result<(String, Vec<String>, Vec<String>), i64> {
    let ptr_sz = if isa.addr_bits <= 32 { 4 } else { 8 };
    let path = read_cstr(mmu, space, path_ptr)?;
    let argv = read_str_array(mmu, space, argv_ptr, ptr_sz, isa)?;
    let envp = read_str_array(mmu, space, envp_ptr, ptr_sz, isa)?;
    Ok((path, argv, envp))
}

fn read_cstr(mmu: &mut SoftMmu, space: AddressSpaceId, addr: u64) -> Result<String, i64> {
    if addr == 0 {
        return Err(EFAULT);
    }
    let mut out = Vec::new();
    for i in 0..MAX_CSTR {
        let mut b = [0u8; 1];
        mmu.read_bytes(Address::new(space, addr.wrapping_add(i as u64)), &mut b)
            .map_err(|_| EFAULT)?;
        if b[0] == 0 {
            break;
        }
        out.push(b[0]);
    }
    Ok(String::from_utf8_lossy(&out).into_owned())
}

fn read_str_array(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    arr_addr: u64,
    ptr_sz: usize,
    isa: &IsaInfo,
) -> Result<Vec<String>, i64> {
    if arr_addr == 0 {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for i in 0..MAX_VEC {
        let ptr_addr = arr_addr.wrapping_add((i * ptr_sz) as u64);
        let p = mmu
            .read_int(Address::new(space, ptr_addr), ptr_sz, isa.endian)
            .map_err(|_| EFAULT)? as u64;
        if p == 0 {
            break;
        }
        out.push(read_cstr(mmu, space, p)?);
    }
    Ok(out)
}

/// Loaded ELF32/ELF64 execution image metadata.
pub(crate) struct LoadedExec {
    /// Initial PC and PPC64 entry registers of the start image.
    pub entry: EntryRegs,
    pub max_end: u64,
    pub auxv: Vec<(u64, u64)>,
    pub thumb: bool,
    /// Lowest address the anonymous `mmap` cursor may hand out (past any interpreter).
    pub mmap_floor: u64,
}

/// Replace `space` with the `PT_LOAD` segments of `image` (plus its `PT_INTERP` interpreter
/// `interp`, when given) and a fresh 2 MiB stack. All validation happens before the caller's
/// address space is cleared; any mapping failure restores the previous memory snapshot.
pub(crate) fn load_exec_elf(
    image: &[u8],
    interp: Option<&[u8]>,
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    isa: &IsaInfo,
) -> Result<LoadedExec, i64> {
    let info = validate_elf_for_isa(image, isa)?;
    let bias = main_load_bias(&info);
    let main_plan = plan_elf_image(image, isa, bias)?;
    let max_end = main_plan.end.max(MIN_BRK_FLOOR);
    let interp_plan = match interp {
        None => None,
        Some(bytes) => {
            let iinfo = validate_elf_for_isa(bytes, isa)?;
            // Address space is cleared below, so only the main image (plus `brk` headroom)
            // constrains placement.
            let floor =
                DEFAULT_MMAP_BASE.max(max_end.saturating_add(BRK_GAP + INTERP_BRK_HEADROOM));
            let slot = interp_slot(&SoftMmu::new(), isa, &iinfo, floor, &main_plan)?;
            Some(InterpPlacement {
                base: slot.base,
                plan: plan_elf_image(bytes, isa, slot.bias)?,
            })
        }
    };
    let prev_mem = mmu.snapshot();
    mmu.clear_space(space);
    let mut load_res = apply_elf_plan(&main_plan, image, mmu, space);
    if load_res.is_ok()
        && let (Some(placed), Some(bytes)) = (&interp_plan, interp)
    {
        load_res = apply_elf_plan(&placed.plan, bytes, mmu, space);
    }
    if load_res.is_ok() {
        load_res = mmu
            .map_range(
                Address::new(space, DEFAULT_STACK_TOP - EXEC_STACK_SIZE),
                EXEC_STACK_SIZE,
                PagePerm::RW | PagePerm::INIT,
            )
            .map_err(|_| ENOMEM);
    }
    if let Err(e) = load_res {
        mmu.restore(&prev_mem);
        return Err(e);
    }
    mmu.record_code_space_invalidation(space);
    let start = interp_plan
        .as_ref()
        .map_or(&main_plan, |placed| &placed.plan);
    let entry = match resolve_entry(mmu, isa, start.flags, start.entry) {
        Ok(entry) => entry,
        Err(e) => {
            mmu.restore(&prev_mem);
            return Err(e);
        }
    };
    let mapped_end = interp_plan
        .as_ref()
        .map_or(main_plan.end, |placed| placed.plan.end);
    let aligned_end =
        crate::linux_user_stack::align_up_checked(mapped_end, PAGE_SIZE as u64).ok_or(ENOMEM)?;
    Ok(LoadedExec {
        entry,
        max_end,
        auxv: match &interp_plan {
            Some(placed) => info
                .to_dynamic_auxv_pairs(bias, placed.base)
                .into_iter()
                .map(|p| (p.key, p.value))
                .collect(),
            None => info.to_auxv_pairs(bias),
        },
        thumb: start.thumb,
        mmap_floor: DEFAULT_MMAP_BASE.max(aligned_end),
    })
}

/// Placement of a `PT_INTERP` interpreter inside a freshly cleared address space.
struct InterpPlacement {
    base: u64,
    plan: ElfLoadPlan,
}

/// Reset architectural context for an `execve` target (preserving `icount`).
pub(crate) fn reset_cpu_for_exec(
    cpu: &mut CpuState,
    isa: &IsaInfo,
    loaded: &LoadedExec,
) -> Result<(), i64> {
    reset_cpu_for_entry(cpu, isa, loaded.entry, loaded.thumb)
}

pub(crate) struct SyscallAbi {
    pub num: u64,
    pub args: [u64; 6],
}

/// Resolved syscall ABI argument values paired with the cached return-register varnode.
pub(crate) struct ResolvedSyscallAbi {
    pub abi: SyscallAbi,
    pub ret_vn: gndli_core::Varnode,
    /// Extra Linux ABI (i386, MIPS, PPC64, LoongArch64) sharing the dispatch core, if any.
    pub ext: Option<ExtLinuxAbi>,
    /// `true` when a stack-passed argument (MIPS O32 args 5/6) was unreadable (`EFAULT`).
    pub stack_fault: bool,
}

/// Cached syscall ABI register varnodes for one [`IsaInfo`], avoiding 8 `RegisterMap` string
/// lookups and 65-byte `Value` copies per guest syscall.
#[derive(Clone, Debug)]
pub(crate) struct CachedSyscallAbi {
    arch: ArchId,
    reg_space: AddressSpaceId,
    reg_count: usize,
    lang_id: String,
    num: gndli_core::Varnode,
    args: [gndli_core::Varnode; 6],
    pub(crate) ret: gndli_core::Varnode,
    ext: Option<ExtLinuxAbi>,
    /// Stack pointer for ABIs passing trailing syscall arguments on the stack (MIPS O32).
    stack_sp: Option<gndli_core::Varnode>,
    /// Number of leading register-passed arguments (`6` unless `stack_sp` is set).
    reg_args: usize,
}

impl CachedSyscallAbi {
    #[inline]
    fn matches(&self, isa: &IsaInfo) -> bool {
        self.arch == isa.arch
            && self.reg_space == isa.register_space
            && self.reg_count == isa.registers.all().len()
            && self.lang_id == isa.language_id
    }

    fn resolve(isa: &IsaInfo, addr: Address) -> Result<Self, EmuExit> {
        let find = |names: &[&str]| -> Result<gndli_core::Varnode, EmuExit> {
            for &n in names {
                if let Some(vn) = isa.registers.varnode_by_name(n) {
                    return Ok(vn);
                }
            }
            Err(EmuExit::HostTrap(format!(
                "{addr}: missing syscall ABI register {names:?}"
            )))
        };
        let (num, args, ret) = match isa.arch {
            ArchId::X86_64 => {
                let rax = find(&["RAX", "EAX"])?;
                (
                    rax,
                    [
                        find(&["RDI", "EDI"])?,
                        find(&["RSI", "ESI"])?,
                        find(&["RDX", "EDX"])?,
                        find(&["R10"])?,
                        find(&["R8"])?,
                        find(&["R9"])?,
                    ],
                    rax,
                )
            }
            ArchId::Aarch64 => {
                let x0 = find(&["x0", "X0"])?;
                (
                    find(&["x8", "X8"])?,
                    [
                        x0,
                        find(&["x1", "X1"])?,
                        find(&["x2", "X2"])?,
                        find(&["x3", "X3"])?,
                        find(&["x4", "X4"])?,
                        find(&["x5", "X5"])?,
                    ],
                    x0,
                )
            }
            ArchId::Arm | ArchId::Thumb => {
                let r0 = find(&["r0", "R0"])?;
                (
                    find(&["r7", "R7"])?,
                    [
                        r0,
                        find(&["r1", "R1"])?,
                        find(&["r2", "R2"])?,
                        find(&["r3", "R3"])?,
                        find(&["r4", "R4"])?,
                        find(&["r5", "R5"])?,
                    ],
                    r0,
                )
            }
            ArchId::Riscv64 | ArchId::Riscv32 => {
                let a0 = find(&["a0", "x10"])?;
                (
                    find(&["a7", "x17"])?,
                    [
                        a0,
                        find(&["a1", "x11"])?,
                        find(&["a2", "x12"])?,
                        find(&["a3", "x13"])?,
                        find(&["a4", "x14"])?,
                        find(&["a5", "x15"])?,
                    ],
                    a0,
                )
            }
            other => {
                let Some(ext) = ExtLinuxAbi::detect(isa) else {
                    return Err(EmuExit::HostTrap(format!(
                        "{addr}: LinuxUserEnv does not support arch {other}"
                    )));
                };
                return Self::resolve_ext(isa, addr, ext);
            }
        };
        Ok(Self {
            arch: isa.arch,
            reg_space: isa.register_space,
            reg_count: isa.registers.all().len(),
            lang_id: isa.language_id.clone(),
            num,
            args,
            ret,
            ext: None,
            stack_sp: None,
            reg_args: SYSCALL_ARG_COUNT,
        })
    }

    fn resolve_ext(isa: &IsaInfo, addr: Address, ext: ExtLinuxAbi) -> Result<Self, EmuExit> {
        let find = |names: &[&str]| -> Result<gndli_core::Varnode, EmuExit> {
            names
                .iter()
                .find_map(|n| isa.registers.varnode_by_name(n))
                .ok_or_else(|| {
                    EmuExit::HostTrap(format!(
                        "{addr}: missing {ext:?} syscall register {names:?}"
                    ))
                })
        };
        let regs = ext.regs();
        let num = find(regs.num)?;
        let ret = find(regs.ret)?;
        let stack_sp = match ext.o32_stack_arg_offset() {
            Some(_) => Some(find(ext.stack_pointer_names())?),
            None => None,
        };
        let mut reg_args = 0usize;
        let mut args = [ret; SYSCALL_ARG_COUNT];
        for (slot, names) in args.iter_mut().zip(regs.args.iter()) {
            if names.is_empty() {
                break;
            }
            *slot = find(names)?;
            reg_args += 1;
        }
        if let Some(names) = regs.err_flag {
            // Validate eagerly so a missing flag register fails at first syscall, not on error.
            let _flag_vn = find(names)?;
        }
        Ok(Self {
            arch: isa.arch,
            reg_space: isa.register_space,
            reg_count: isa.registers.all().len(),
            lang_id: isa.language_id.clone(),
            num,
            args,
            ret,
            ext: Some(ext),
            stack_sp,
            reg_args,
        })
    }
}

pub(crate) fn read_syscall_abi_cached(
    cache: &mut Option<Box<CachedSyscallAbi>>,
    cpu: &CpuState,
    mmu: &mut SoftMmu,
    isa: &IsaInfo,
    addr: Address,
) -> Result<ResolvedSyscallAbi, EmuExit> {
    if !cache.as_deref().is_some_and(|c| c.matches(isa)) {
        *cache = Some(Box::new(CachedSyscallAbi::resolve(isa, addr)?));
    }
    let Some(c) = cache.as_deref() else {
        return Err(EmuExit::HostTrap(format!(
            "{addr}: syscall ABI cache missing"
        )));
    };
    let read_one = |vn: gndli_core::Varnode| -> Result<u64, EmuExit> {
        if let Some(v) = cpu.read_varnode_u64_le(vn) {
            return Ok(v);
        }
        cpu.read_varnode(vn)
            .map(|v| v.as_u64())
            .map_err(|e| EmuExit::HostTrap(format!("{addr}: {e}")))
    };
    let mut args = [0u64; SYSCALL_ARG_COUNT];
    for (slot, &vn) in args.iter_mut().zip(c.args.iter()).take(c.reg_args) {
        *slot = read_one(vn)?;
    }
    let mut stack_fault = false;
    if let (Some(sp_vn), Some(base_off)) = (
        c.stack_sp,
        c.ext.and_then(ExtLinuxAbi::o32_stack_arg_offset),
    ) {
        let sp = read_one(sp_vn)?;
        let word = u64::from(isa.addr_bits.min(u64::BITS) / u8::BITS);
        for (i, slot) in args.iter_mut().enumerate().skip(c.reg_args) {
            let off = base_off + (i - c.reg_args) as u64 * word;
            let at = Address::new(isa.default_space, sp.wrapping_add(off));
            match mmu.read_int(at, word as usize, isa.endian) {
                Ok(v) => *slot = v as u64,
                Err(_fault) => stack_fault = true,
            }
        }
    }
    Ok(ResolvedSyscallAbi {
        abi: SyscallAbi {
            num: read_one(c.num)?,
            args,
        },
        ret_vn: c.ret,
        ext: c.ext,
        stack_fault,
    })
}

pub(crate) fn set_sp_reg(cpu: &mut CpuState, isa: &IsaInfo, sp: u64) -> Result<(), EmuExit> {
    let names: &[&str] = match isa.arch {
        ArchId::X86_64 => &["RSP"],
        ArchId::Aarch64 => &["sp", "SP"],
        ArchId::Arm | ArchId::Thumb => &["sp", "SP", "r13"],
        ArchId::Riscv64 | ArchId::Riscv32 => &["sp", "x2"],
        _ => {
            if let Some(ext) = ExtLinuxAbi::detect(isa) {
                for &n in ext.stack_pointer_names() {
                    if cpu.set_reg(isa, n, u128::from(sp)).is_ok() {
                        return Ok(());
                    }
                }
            }
            if let Some(sp_name) = isa.stack_pointer.as_deref() {
                return cpu
                    .set_reg(isa, sp_name, u128::from(sp))
                    .map_err(|e| EmuExit::HostTrap(e.to_string()));
            }
            return Ok(());
        }
    };
    for &n in names {
        if cpu.set_reg(isa, n, u128::from(sp)).is_ok() {
            return Ok(());
        }
    }
    Err(EmuExit::HostTrap(format!(
        "missing stack pointer register for {}",
        isa.arch
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linux_user_threads::ReservationSet;
    use crate::mem::MemSnapshot;

    fn dummy_child(ppid: u32, cpu: &CpuState, mem: &MemSnapshot) -> ProcContext {
        ProcContext {
            pid: 0,
            ppid,
            tid: 0,
            tid_address: 0,
            robust_list: 0,
            brk_base: 0,
            brk_cur: 0,
            mmap_next: 0,
            mmap_high_next: 0,
            reserved: ReservationSet::default(),
            threads: ThreadState::default(),
            cpu: cpu.clone(),
            mem: mem.clone(),
            pipe_ends: new_fast_map(),
            files: BTreeMap::new(),
            stdio_open: [true, true, true],
            stdio_aliases: BTreeMap::new(),
            fd_cloexec: gndli_core::new_fast_set(),
            fd_nonblock: gndli_core::new_fast_set(),
            cwd: "/".to_string(),
            epolls: BTreeMap::new(),
            special_fds: BTreeMap::new(),
            shared_maps: Vec::new(),
        }
    }

    #[test]
    fn find_child_returns_lowest_matching_pid() {
        let info = gndli_sleigh::IsaInfo {
            language_id: "mock:x86_64".into(),
            arch: ArchId::X86_64,
            endian: gndli_core::Endianness::Little,
            addr_bits: 64,
            spaces: Vec::new(),
            default_space: AddressSpaceId(0),
            const_space: AddressSpaceId(1),
            register_space: AddressSpaceId(2),
            unique_space: AddressSpaceId(3),
            registers: gndli_sleigh::RegisterMap::new(AddressSpaceId(2), Vec::new()),
            context_fields: Vec::new(),
            user_ops: Vec::new(),
            program_counter: None,
            stack_pointer: None,
            default_context: gndli_sleigh::ContextState::ZERO,
            noflow_mask: gndli_sleigh::ContextState::ZERO,
            max_inst_len: 16,
            unique_base: 0,
            unique_mask: 0,
        };
        let cpu = CpuState::new(&info);
        let mut mmu = SoftMmu::new();
        let mem = mmu.snapshot();
        let mut ps = ProcState::new(1000);
        for pid in [1050u32, 1012, 1099, 1003, 1027] {
            let mut c = dummy_child(1000, &cpu, &mem);
            c.pid = pid;
            ps.children.insert(pid, c);
        }
        let mut other = dummy_child(999, &cpu, &mem);
        other.pid = 1001;
        ps.children.insert(1001, other);
        assert_eq!(ps.find_child(1000, -1), Some(1003));
        assert_eq!(ps.find_child(1000, 0), Some(1003));
        assert_eq!(ps.find_child(1000, 1050), Some(1050));
        assert_eq!(ps.find_child(1000, 1001), None);
    }
}

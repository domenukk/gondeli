//! Deterministic cooperative multi-process (`fork`/`vfork`/`execve`/`wait4`) and in-memory
//! pipe support for [`crate::linux_user::LinuxUserEnv`].
//!
//! Strictly `#![forbid(unsafe_code)]`, `wasm32`-clean, and fail-closed on `execve` (only images
//! explicitly registered via [`crate::linux_user::LinuxUserEnv::register_exec_image`] can be
//! executed; zero host filesystem access).

use std::collections::{BTreeMap, VecDeque};

use gndli_core::{Address, AddressSpaceId, ArchId, FastMap, new_fast_map};
use gndli_sleigh::IsaInfo;

use crate::elf_auxv::ElfAuxvInfo;
use crate::error::EmuExit;
use crate::linux_user::DEFAULT_STACK_TOP;
use crate::linux_user_threads::{ReservationSet, ThreadState, syscall_insn_len, write_ret};
use crate::mem::{MemSnapshot, PAGE_MASK, PAGE_SIZE, PagePerm, SoftMmu};
use crate::state::CpuState;

const ECHILD: i64 = -10;
const ENOENT: i64 = -2;
const ENOEXEC: i64 = -8;
const EFAULT: i64 = -14;
const ENOMEM: i64 = -12;
const WNOHANG: u64 = 1;
const PT_LOAD: u32 = 1;
const PF_X: u32 = 1;
const PF_W: u32 = 2;
const PF_R: u32 = 4;
const MAX_CSTR: usize = 4_096;
const MAX_VEC: usize = 256;
const MAX_PIPE_BYTES: usize = 4 * 1024 * 1024;
const MAX_EXEC_MEM_BYTES: u64 = 256 * 1024 * 1024;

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
    pub children: FastMap<u32, ProcContext>,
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
            children: new_fast_map(),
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

/// Read `(pathname, argv, envp)` from guest memory for `execve`.
pub(crate) fn read_execve_args(
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    isa: &IsaInfo,
    args: &[u64; 6],
) -> Result<(String, Vec<String>, Vec<String>), i64> {
    let ptr_sz = if isa.addr_bits <= 32 { 4 } else { 8 };
    let path = read_cstr(mmu, space, args[0])?;
    let argv = read_str_array(mmu, space, args[1], ptr_sz, isa)?;
    let envp = read_str_array(mmu, space, args[2], ptr_sz, isa)?;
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
    pub entry: u64,
    pub max_end: u64,
    pub auxv: Vec<(u64, u64)>,
    pub thumb: bool,
}

/// Replace `space` with the `PT_LOAD` segments of `image` and a fresh 2 MiB stack.
pub(crate) fn load_exec_elf(
    image: &[u8],
    mmu: &mut SoftMmu,
    space: AddressSpaceId,
    isa: &IsaInfo,
) -> Result<LoadedExec, i64> {
    let info = ElfAuxvInfo::parse(image).ok_or(ENOEXEC)?;
    let is_64 = image[4] == 2;
    let be = image[5] == 2;
    if is_64 != (isa.addr_bits >= 64) {
        return Err(ENOEXEC);
    }
    if be != (isa.endian == gndli_core::Endianness::Big) {
        return Err(ENOEXEC);
    }
    let e_machine = image.get(18..20).ok_or(ENOEXEC).map(|b| {
        if be {
            u16::from_be_bytes([b[0], b[1]])
        } else {
            u16::from_le_bytes([b[0], b[1]])
        }
    })?;
    let expected_machine = match isa.arch {
        ArchId::X86_64 => Some(62u16),
        ArchId::X86 => Some(3),
        ArchId::Aarch64 => Some(183),
        ArchId::Arm | ArchId::Thumb => Some(40),
        ArchId::Riscv64 | ArchId::Riscv32 => Some(243),
        ArchId::Mips32 | ArchId::Mips64 => Some(8),
        _ => None,
    };
    if let Some(want) = expected_machine
        && e_machine != want
    {
        return Err(ENOEXEC);
    }
    let e_phoff = if is_64 {
        r64(image, 32, be)
    } else {
        r32(image, 28, be).map(u64::from)
    }
    .ok_or(ENOEXEC)?;
    let min_ent = if is_64 { 56u64 } else { 32u64 };
    if info.phent < min_ent {
        return Err(ENOEXEC);
    }
    let load_bias = if info.is_pie && info.min_load_vaddr == 0 {
        0x0040_0000u64
    } else {
        0
    };
    let mut segs = Vec::new();
    for i in 0..info.phnum.min(4096) {
        let off = e_phoff
            .checked_add(i.checked_mul(info.phent).ok_or(ENOEXEC)?)
            .and_then(|v| usize::try_from(v).ok()) // HYGIENE: checked ELF phdr bounds
            .ok_or(ENOEXEC)?;
        let (pt, pf, poff, pv, pfs, pms) = if is_64 {
            (
                r32(image, off, be).ok_or(ENOEXEC)?,
                r32(image, off + 4, be).ok_or(ENOEXEC)?,
                r64(image, off + 8, be).ok_or(ENOEXEC)?,
                r64(image, off + 16, be).ok_or(ENOEXEC)?,
                r64(image, off + 32, be).ok_or(ENOEXEC)?,
                r64(image, off + 40, be).ok_or(ENOEXEC)?,
            )
        } else {
            (
                r32(image, off, be).ok_or(ENOEXEC)?,
                r32(image, off + 24, be).ok_or(ENOEXEC)?,
                u64::from(r32(image, off + 4, be).ok_or(ENOEXEC)?),
                u64::from(r32(image, off + 8, be).ok_or(ENOEXEC)?),
                u64::from(r32(image, off + 16, be).ok_or(ENOEXEC)?),
                u64::from(r32(image, off + 20, be).ok_or(ENOEXEC)?),
            )
        };
        if pt != PT_LOAD || pms == 0 {
            continue;
        }
        if pfs > pms {
            return Err(ENOEXEC);
        }
        let end_off = poff.checked_add(pfs).ok_or(ENOEXEC)?;
        if end_off > image.len() as u64 {
            return Err(ENOEXEC);
        }
        let vaddr = pv.checked_add(load_bias).ok_or(ENOEXEC)?;
        segs.push((pf, poff as usize, vaddr, pfs as usize, pms));
    }
    if segs.is_empty() {
        return Err(ENOEXEC);
    }
    // Validate bounds, cap total virtual image bytes, and union permissions for any shared 4 KiB
    // pages BEFORE clearing the caller's address space.
    let max_pages = (MAX_EXEC_MEM_BYTES / PAGE_SIZE as u64) as usize;
    let mut page_perms: BTreeMap<u64, PagePerm> = BTreeMap::new();
    let mut max_end = 0x1000_0000u64;
    for &(pf, _, vaddr, _, memsz) in &segs {
        let mut bits = PagePerm::MAP.bits() | PagePerm::INIT.bits();
        if (pf & PF_R) != 0 {
            bits |= PagePerm::READ.bits();
        }
        if (pf & PF_W) != 0 {
            bits |= PagePerm::WRITE.bits();
        }
        if (pf & PF_X) != 0 {
            bits |= PagePerm::EXEC.bits();
        }
        let perm = PagePerm::from_bits_retain(bits);
        let page_base = vaddr & !PAGE_MASK;
        let span_end = vaddr.checked_add(memsz).ok_or(ENOMEM)?;
        let map_len = (span_end - page_base)
            .checked_add(PAGE_MASK)
            .ok_or(ENOMEM)?
            & !PAGE_MASK;
        let npages = (map_len.max(PAGE_SIZE as u64)) / PAGE_SIZE as u64;
        if npages > max_pages as u64 {
            return Err(ENOMEM);
        }
        for p in 0..npages {
            let paddr = page_base.checked_add(p * PAGE_SIZE as u64).ok_or(ENOMEM)?;
            let entry = page_perms.entry(paddr).or_insert(PagePerm::empty());
            *entry |= perm;
            if page_perms.len() > max_pages {
                return Err(ENOMEM);
            }
        }
        if span_end > max_end {
            max_end = span_end;
        }
    }
    let stack_size = 2 * 1024 * 1024u64;
    let prev_mem = mmu.snapshot();
    mmu.clear_space(space);
    let mut map_run = |run_start: u64, run_len: u64, run_perm: PagePerm| -> Result<(), i64> {
        mmu.map_range(Address::new(space, run_start), run_len, run_perm)
            .map_err(|_| ENOMEM)
    };
    let mut run: Option<(u64, u64, PagePerm)> = None;
    let mut load_res: Result<(), i64> = Ok(());
    for (&paddr, &perm) in &page_perms {
        match run {
            Some((rs, rl, rp)) if rs.checked_add(rl) == Some(paddr) && rp == perm => {
                run = Some((rs, rl + PAGE_SIZE as u64, rp));
            }
            Some((rs, rl, rp)) => {
                if let Err(e) = map_run(rs, rl, rp) {
                    load_res = Err(e);
                    break;
                }
                run = Some((paddr, PAGE_SIZE as u64, perm));
            }
            None => run = Some((paddr, PAGE_SIZE as u64, perm)),
        }
    }
    if load_res.is_ok()
        && let Some((rs, rl, rp)) = run
    {
        load_res = map_run(rs, rl, rp);
    }
    if load_res.is_ok() {
        for (_, poff, vaddr, filesz, _) in segs {
            if filesz > 0
                && mmu
                    .write_bytes_raw(
                        Address::new(space, vaddr),
                        &image[poff..poff + filesz],
                        true,
                    )
                    .is_err()
            {
                load_res = Err(ENOMEM);
                break;
            }
        }
    }
    if load_res.is_ok() {
        load_res = mmu
            .map_range(
                Address::new(space, DEFAULT_STACK_TOP - stack_size),
                stack_size,
                PagePerm::RW | PagePerm::INIT,
            )
            .map_err(|_| ENOMEM);
    }
    if let Err(e) = load_res {
        mmu.restore(&prev_mem);
        return Err(e);
    }
    mmu.record_code_space_invalidation(space);
    let raw_entry = info.entry.wrapping_add(load_bias);
    let thumb = matches!(isa.arch, ArchId::Thumb)
        || (matches!(isa.arch, ArchId::Arm) && (raw_entry & 1) != 0);
    let entry = if matches!(isa.arch, ArchId::Arm | ArchId::Thumb) {
        raw_entry & !1
    } else {
        raw_entry
    };
    Ok(LoadedExec {
        entry,
        max_end,
        auxv: info.to_auxv_pairs(load_bias),
        thumb,
    })
}

/// Reset architectural context for an `execve` target (preserving `icount`).
pub(crate) fn reset_cpu_for_exec(cpu: &mut CpuState, isa: &IsaInfo, loaded: &LoadedExec) {
    let icount = cpu.icount;
    *cpu = CpuState::new(isa);
    cpu.icount = icount;
    let mut ctx = isa.default_context;
    if matches!(isa.arch, ArchId::Arm | ArchId::Thumb) {
        let _ok = isa.set_context_field(&mut ctx, "TMode", u64::from(loaded.thumb));
    }
    cpu.context = ctx;
    cpu.pc = Address::new(isa.default_space, loaded.entry);
    cpu.sync_pc_to_reg();
}

pub(crate) const fn enoent() -> i64 {
    ENOENT
}

pub(crate) struct SyscallAbi {
    pub num: u64,
    pub args: [u64; 6],
}

/// Resolved syscall ABI argument values paired with the cached return-register varnode.
pub(crate) struct ResolvedSyscallAbi {
    pub abi: SyscallAbi,
    pub ret_vn: gndli_core::Varnode,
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
                return Err(EmuExit::HostTrap(format!(
                    "{addr}: LinuxUserEnv does not support arch {other}"
                )));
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
        })
    }
}

pub(crate) fn read_syscall_abi_cached(
    cache: &mut Option<Box<CachedSyscallAbi>>,
    cpu: &CpuState,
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
    Ok(ResolvedSyscallAbi {
        abi: SyscallAbi {
            num: read_one(c.num)?,
            args: [
                read_one(c.args[0])?,
                read_one(c.args[1])?,
                read_one(c.args[2])?,
                read_one(c.args[3])?,
                read_one(c.args[4])?,
                read_one(c.args[5])?,
            ],
        },
        ret_vn: c.ret,
    })
}

pub(crate) fn set_sp_reg(cpu: &mut CpuState, isa: &IsaInfo, sp: u64) -> Result<(), EmuExit> {
    let names: &[&str] = match isa.arch {
        ArchId::X86_64 => &["RSP"],
        ArchId::Aarch64 => &["sp", "SP"],
        ArchId::Arm | ArchId::Thumb => &["sp", "SP", "r13"],
        ArchId::Riscv64 | ArchId::Riscv32 => &["sp", "x2"],
        _ => {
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

fn r32(b: &[u8], off: usize, be: bool) -> Option<u32> {
    let s: [u8; 4] = b.get(off..off + 4)?.try_into().ok()?; // HYGIENE: exact 4-byte slice
    Some(if be {
        u32::from_be_bytes(s)
    } else {
        u32::from_le_bytes(s)
    })
}

fn r64(b: &[u8], off: usize, be: bool) -> Option<u64> {
    let s: [u8; 8] = b.get(off..off + 8)?.try_into().ok()?; // HYGIENE: exact 8-byte slice
    Some(if be {
        u64::from_be_bytes(s)
    } else {
        u64::from_le_bytes(s)
    })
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

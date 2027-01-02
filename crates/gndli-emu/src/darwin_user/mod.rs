// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room Darwin / macOS Mach-O 64-bit (`arm64` & `x86_64`) user-mode execution environment.
//!
//! Loads Mach-O 64-bit executables (including Fat/Universal slices), maps segments (`__TEXT`,
//! `__DATA`, `__DATA_CONST`, etc.), sets up the macOS stack (`argc`, `argv`, `envp`, `apple`),
//! maps minimal read-only `commpage` and TLS (`TPIDRRO_EL0` / `GS`), dispatches XNU BSD syscalls
//! and Mach traps, captures `stdout`/`stderr` + exit code, and strictly enforces [`crate::HostFsPolicy`]
//! confinement (100% `wasm32-unknown-unknown`-compatible and `#![forbid(unsafe_code)]`).

pub mod bsd_syscalls;
pub mod loader;
pub mod mach_traps;

use std::collections::BTreeMap;
#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;
use std::sync::Arc;

use gndli_core::{Address, AddressSpaceId, ArchId};
use gndli_sleigh::IsaInfo;

use crate::error::EmuExit;
use crate::linux_user_config::{
    HostFsMode, LinuxUserConfig, LinuxUserConfigError, SharedInputSource, SharedOutputSink,
    StdioHooks,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::linux_user_hostfs::ConfinedRoot;
use crate::linux_user_stack::{align_up, set_opt_reg};
use crate::mem::{PAGE_SIZE, PagePerm, SoftMmu};
use crate::overlay_handlers::{NondetSource, SyscallHandler, SyscallKind, splitmix64};
use crate::state::CpuState;

pub use loader::{DarwinExecRequest, DarwinLoadError, DarwinLoadReport, is_macho_image};

/// XNU x86_64 Mach trap syscall class mask (`1 << 24`).
pub const SYSCALL_CLASS_MACH: u64 = 0x0100_0000;
/// XNU x86_64 BSD/Unix syscall class mask (`2 << 24`).
pub const SYSCALL_CLASS_UNIX: u64 = 0x0200_0000;
/// XNU x86_64 machine-dependent trap class mask (`3 << 24`).
pub const SYSCALL_CLASS_MDEP: u64 = 0x0300_0000;
/// XNU x86_64 syscall class mask bits.
const SYSCALL_CLASS_MASK: u64 = 0xff00_0000;
/// XNU x86_64 syscall number mask bits.
const SYSCALL_NUMBER_MASK: u64 = 0x00ff_ffff;

/// XNU arm64 fasttrap `x16` value for `mach_absolute_time`.
pub const ARM64_FASTTRAP_MACH_ABSOLUTE_TIME: u64 = 0x8000_0000;
/// XNU arm64 fasttrap `x16` value for `thread_set_tsd_base`.
pub const ARM64_FASTTRAP_SET_TSD_BASE: u64 = 0x8000_0003;

/// Maximum guest virtual allocation size (256 MiB).
pub(crate) const MAX_DARWIN_VM_BYTES: u64 = 256 * 1024 * 1024;
/// Maximum guest file size (256 MiB).
pub(crate) const MAX_DARWIN_FILE_BYTES: u64 = 256 * 1024 * 1024;
/// Maximum single read/write I/O chunk size (16 MiB).
pub(crate) const MAX_DARWIN_IO_CHUNK: usize = 16 * 1024 * 1024;

/// Default Mach task port returned by `task_self_trap`.
pub const MACH_TASK_SELF_PORT: u32 = 0x0103;
/// Default Mach thread port returned by `thread_self_trap`.
pub const MACH_THREAD_SELF_PORT: u32 = 0x0203;
/// Default Mach host port returned by `host_self_trap`.
pub const MACH_HOST_SELF_PORT: u32 = 0x0303;

/// One open Darwin guest file descriptor (`fd >= 3`).
#[derive(Clone, Debug)]
pub(crate) struct DarwinFile {
    pub guest_path: String,
    pub data: Arc<Vec<u8>>,
    pub pos: u64,
    pub readable: bool,
    pub writable: bool,
    pub append: bool,
    pub is_dir: bool,
    pub cloexec: bool,
    #[cfg(not(target_arch = "wasm32"))]
    pub host_path: Option<PathBuf>,
}

/// Deterministic Darwin / macOS Mach-O (`arm64` & `x86_64`) user-mode execution environment.
#[derive(Clone, Debug)]
pub struct DarwinUserEnv {
    pub(crate) stdin: Vec<u8>,
    pub(crate) stdin_pos: usize,
    pub(crate) stdout: Vec<u8>,
    pub(crate) stderr: Vec<u8>,
    pub(crate) stdio: StdioHooks,
    pub(crate) mmap_next: u64,
    pub(crate) commpage_addr: u64,
    pub(crate) tls_addr: u64,
    pub(crate) next_fd: i32,
    pub(crate) files: BTreeMap<i32, DarwinFile>,
    pub(crate) virtual_files: BTreeMap<String, Arc<Vec<u8>>>,
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) host_root: Option<ConfinedRoot>,
    pub(crate) host_fs_mode: HostFsMode,
    pub(crate) pid: u32,
    pub(crate) uid: u32,
    pub(crate) gid: u32,
    pub(crate) next_mach_port: u32,
    pub(crate) rng_state: u64,
    pub(crate) exit_code: Option<i32>,
}

impl Default for DarwinUserEnv {
    fn default() -> Self {
        Self::new()
    }
}

impl DarwinUserEnv {
    /// Create a hermetic Darwin user-mode environment with deterministic IDs and PRNG seed.
    #[must_use]
    pub fn new() -> Self {
        Self {
            stdin: Vec::new(),
            stdin_pos: 0,
            stdout: Vec::new(),
            stderr: Vec::new(),
            stdio: StdioHooks::default(),
            mmap_next: 0x0000_0002_0000_0000,
            commpage_addr: 0,
            tls_addr: 0,
            next_fd: 3,
            files: BTreeMap::new(),
            virtual_files: BTreeMap::new(),
            #[cfg(not(target_arch = "wasm32"))]
            host_root: None,
            host_fs_mode: HostFsMode::HermeticOnly,
            pid: 1000,
            uid: 1000,
            gid: 1000,
            next_mach_port: 0x1003,
            rng_state: 0x6461_7277_696e_3634,
            exit_code: None,
        }
    }

    /// Create a Darwin user-mode environment with explicit [`LinuxUserConfig`] confinement.
    ///
    /// # Errors
    ///
    /// Propagates [`LinuxUserConfigError`] when `config` is denied by sandbox policy or invalid.
    pub fn with_config(config: &LinuxUserConfig) -> Result<Self, LinuxUserConfigError> {
        let mut env = Self::new();
        env.apply_config(config)?;
        Ok(env)
    }

    /// Validate and apply a host-filesystem confinement [`LinuxUserConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`LinuxUserConfigError`] when host-FS access is forbidden or invalid.
    pub fn apply_config(&mut self, config: &LinuxUserConfig) -> Result<(), LinuxUserConfigError> {
        config.validate()?;
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.host_root = match &config.host_fs {
                HostFsMode::HermeticOnly => None,
                HostFsMode::SysrootReadOnly(root) => Some(ConfinedRoot::new(root, false)?),
                HostFsMode::SysrootReadWrite(root) => Some(ConfinedRoot::new(root, true)?),
            };
        }
        self.host_fs_mode = config.host_fs.clone();
        Ok(())
    }

    /// Return the active guest filesystem view.
    #[must_use]
    pub const fn host_fs_mode(&self) -> &HostFsMode {
        &self.host_fs_mode
    }

    /// Register an in-memory read-only guest file (accessible on every target including `wasm32`).
    pub fn register_guest_file(&mut self, guest_path: &str, bytes: Vec<u8>) {
        let norm = crate::linux_user_fs::normalize_guest_path(guest_path);
        let _prev = self.virtual_files.insert(norm, Arc::new(bytes));
    }

    /// Replace buffered guest `stdin` bytes and reset the read cursor to `0`.
    pub fn set_stdin(&mut self, data: Vec<u8>) {
        self.stdin = data;
        self.stdin_pos = 0;
    }

    /// Attach or detach a live sink receiving guest `stdout` writes.
    pub fn set_stdout_sink(&mut self, sink: Option<SharedOutputSink>) {
        self.stdio.stdout = sink;
    }

    /// Attach or detach a live sink receiving guest `stderr` writes.
    pub fn set_stderr_sink(&mut self, sink: Option<SharedOutputSink>) {
        self.stdio.stderr = sink;
    }

    /// Attach or detach a live `stdin` source consulted after buffered `stdin` is exhausted.
    pub fn set_stdin_source(&mut self, source: Option<SharedInputSource>) {
        self.stdio.stdin = source;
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

    /// Return the guest exit code if `exit(1)` was invoked.
    #[must_use]
    pub const fn exit_code(&self) -> Option<i32> {
        self.exit_code
    }

    /// Return the mapped read-only commpage base address.
    #[must_use]
    pub const fn commpage_addr(&self) -> u64 {
        self.commpage_addr
    }

    /// Return the mapped TLS/TSD page base address.
    #[must_use]
    pub const fn tls_addr(&self) -> u64 {
        self.tls_addr
    }

    pub(crate) fn write_stdout(&mut self, data: &[u8]) {
        self.stdout.extend_from_slice(data);
        self.stdio.emit(1, data);
    }

    pub(crate) fn write_stderr(&mut self, data: &[u8]) {
        self.stderr.extend_from_slice(data);
        self.stdio.emit(2, data);
    }

    pub(crate) fn read_stdin(&mut self, max_len: usize) -> Vec<u8> {
        if self.stdin_pos < self.stdin.len() {
            let avail = self.stdin.len() - self.stdin_pos;
            let take = max_len.min(avail);
            let out = self.stdin[self.stdin_pos..self.stdin_pos + take].to_vec();
            self.stdin_pos += take;
            return out;
        }
        self.stdio.pull_stdin(max_len)
    }

    pub(crate) fn next_rand_bytes(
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

    pub(crate) fn alloc_anonymous_pages(
        &mut self,
        mmu: &mut SoftMmu,
        space: AddressSpaceId,
        hint: u64,
        size: u64,
        perm: PagePerm,
        fixed: bool,
    ) -> Option<u64> {
        if size == 0 || size > MAX_DARWIN_VM_BYTES {
            return None;
        }
        let len = align_up(size, PAGE_SIZE as u64);
        let base = if fixed && hint != 0 {
            let aligned = hint & !(PAGE_SIZE as u64 - 1);
            let end = aligned.checked_add(len)?;
            if mmu.has_any_mapped_in_range(space, aligned, end) {
                let _unmapped = mmu.unmap_range(Address::new(space, aligned), len);
            }
            aligned
        } else if hint != 0 {
            let aligned = hint & !(PAGE_SIZE as u64 - 1);
            let end = aligned.checked_add(len)?;
            if !mmu.has_any_mapped_in_range(space, aligned, end) {
                aligned
            } else {
                self.find_free_mmap_range(mmu, space, len)?
            }
        } else {
            self.find_free_mmap_range(mmu, space, len)?
        };
        if let Err(_fault) = mmu.map_range(Address::new(space, base), len, perm) {
            return None;
        }
        Some(base)
    }

    fn find_free_mmap_range(
        &mut self,
        mmu: &SoftMmu,
        space: AddressSpaceId,
        len: u64,
    ) -> Option<u64> {
        let mut cand = align_up(self.mmap_next, PAGE_SIZE as u64);
        for _ in 0..4_096 {
            let end = cand.checked_add(len)?;
            if !mmu.has_any_mapped_in_range(space, cand, end) {
                self.mmap_next = align_up(end, PAGE_SIZE as u64);
                return Some(cand);
            }
            cand = align_up(end, 0x1_0000);
        }
        None
    }
}

/// Result of a Darwin BSD syscall (`Ok` sets carry=0, `Err(errno)` sets carry=1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BsdOutcome {
    /// Successful return (`r0`, optional second return register `r1`).
    Ok(u64, Option<u64>),
    /// Positive BSD errno (sets carry flag CF=1 / C=1).
    Err(u64),
    /// Terminate process with exit code.
    Exit(i32),
}

fn read_reg(cpu: &CpuState, isa: &IsaInfo, name: &str) -> u64 {
    cpu.get_reg(isa, name).map_or(0, |v| v as u64)
}

fn sync_a64_carry(cpu: &mut CpuState, isa: &IsaInfo, carry: bool) {
    let bit = u64::from(carry);
    set_opt_reg(cpu, isa, "CY", bit);
    set_opt_reg(cpu, isa, "tmpCY", bit);
    for name in ["nzcv", "NZCV"] {
        if let Ok(cur) = cpu.get_reg(isa, name) {
            let cur64 = cur as u64;
            let next = if carry {
                cur64 | (1u64 << 29)
            } else {
                cur64 & !(1u64 << 29)
            };
            let _ok = cpu.set_reg(isa, name, u128::from(next));
        }
    }
}

fn set_bsd_return(
    cpu: &mut CpuState,
    isa: &IsaInfo,
    outcome: BsdOutcome,
) -> Result<Option<i32>, EmuExit> {
    match outcome {
        BsdOutcome::Exit(code) => Ok(Some(code)),
        BsdOutcome::Ok(val, val2) => {
            match isa.arch {
                ArchId::X86_64 => {
                    cpu.set_reg(isa, "RAX", u128::from(val))
                        .map_err(|e| EmuExit::HostTrap(format!("write RAX: {e}")))?;
                    if let Some(v2) = val2 {
                        set_opt_reg(cpu, isa, "RDX", v2);
                    }
                    set_opt_reg(cpu, isa, "CF", 0);
                }
                ArchId::Aarch64 => {
                    cpu.set_reg(isa, "x0", u128::from(val))
                        .map_err(|e| EmuExit::HostTrap(format!("write x0: {e}")))?;
                    if let Some(v2) = val2 {
                        set_opt_reg(cpu, isa, "x1", v2);
                    }
                    sync_a64_carry(cpu, isa, false);
                }
                other => {
                    return Err(EmuExit::HostTrap(format!(
                        "unsupported Darwin arch {other:?}"
                    )));
                }
            }
            Ok(None)
        }
        BsdOutcome::Err(errno) => {
            match isa.arch {
                ArchId::X86_64 => {
                    cpu.set_reg(isa, "RAX", u128::from(errno))
                        .map_err(|e| EmuExit::HostTrap(format!("write RAX: {e}")))?;
                    set_opt_reg(cpu, isa, "CF", 1);
                }
                ArchId::Aarch64 => {
                    cpu.set_reg(isa, "x0", u128::from(errno))
                        .map_err(|e| EmuExit::HostTrap(format!("write x0: {e}")))?;
                    sync_a64_carry(cpu, isa, true);
                }
                other => {
                    return Err(EmuExit::HostTrap(format!(
                        "unsupported Darwin arch {other:?}"
                    )));
                }
            }
            Ok(None)
        }
    }
}

fn set_mach_return(cpu: &mut CpuState, isa: &IsaInfo, val: u64) -> Result<(), EmuExit> {
    let reg = match isa.arch {
        ArchId::X86_64 => "RAX",
        ArchId::Aarch64 => "x0",
        other => {
            return Err(EmuExit::HostTrap(format!(
                "unsupported Darwin arch {other:?}"
            )));
        }
    };
    cpu.set_reg(isa, reg, u128::from(val))
        .map_err(|e| EmuExit::HostTrap(format!("write {reg}: {e}")))
}

impl SyscallHandler for DarwinUserEnv {
    fn handle_syscall(
        &mut self,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        addr: Address,
        kind: SyscallKind,
        nondet: Option<&mut dyn NondetSource>,
    ) -> Result<Option<i32>, EmuExit> {
        match isa.arch {
            ArchId::X86_64 => {
                if !matches!(kind, SyscallKind::Syscall) {
                    return Err(EmuExit::HostTrap(format!(
                        "unexpected Darwin x86_64 trap {kind:?} at {:#x}",
                        addr.offset
                    )));
                }
                let raw = read_reg(cpu, isa, "RAX");
                let class = raw & SYSCALL_CLASS_MASK;
                let num = raw & SYSCALL_NUMBER_MASK;
                let args = [
                    read_reg(cpu, isa, "RDI"),
                    read_reg(cpu, isa, "RSI"),
                    read_reg(cpu, isa, "RDX"),
                    read_reg(cpu, isa, "R10"),
                    read_reg(cpu, isa, "R8"),
                    read_reg(cpu, isa, "R9"),
                ];
                match class {
                    SYSCALL_CLASS_UNIX => {
                        let (bsd_num, bsd_args) = if num == 0 {
                            (args[0], [args[1], args[2], args[3], args[4], args[5], 0])
                        } else {
                            (num, args)
                        };
                        let outcome = bsd_syscalls::dispatch_bsd(
                            self, cpu, mmu, isa, bsd_num, &bsd_args, nondet,
                        )?;
                        if let BsdOutcome::Exit(code) = outcome {
                            self.exit_code = Some(code);
                        }
                        set_bsd_return(cpu, isa, outcome)
                    }
                    SYSCALL_CLASS_MACH => {
                        let trap_num = -(num as i64);
                        let ret =
                            mach_traps::dispatch_mach_trap(self, cpu, mmu, isa, trap_num, &args)?;
                        set_mach_return(cpu, isa, ret)?;
                        Ok(None)
                    }
                    SYSCALL_CLASS_MDEP => {
                        // thread_fast_set_cthread_self (3): set GS base.
                        if num == 3 {
                            cpu.seg_bases.gs_base = args[0];
                            set_opt_reg(cpu, isa, "GS_OFFSET", args[0]);
                            self.tls_addr = args[0];
                        }
                        set_mach_return(cpu, isa, 0)?;
                        Ok(None)
                    }
                    _ => {
                        // Fallback: treat unprefixed small numbers as BSD syscalls.
                        let outcome =
                            bsd_syscalls::dispatch_bsd(self, cpu, mmu, isa, raw, &args, nondet)?;
                        if let BsdOutcome::Exit(code) = outcome {
                            self.exit_code = Some(code);
                        }
                        set_bsd_return(cpu, isa, outcome)
                    }
                }
            }
            ArchId::Aarch64 => {
                if !matches!(kind, SyscallKind::Svc(_)) {
                    return Err(EmuExit::HostTrap(format!(
                        "unexpected Darwin arm64 trap {kind:?} at {:#x}",
                        addr.offset
                    )));
                }
                let raw_x16 = read_reg(cpu, isa, "x16");
                let args = [
                    read_reg(cpu, isa, "x0"),
                    read_reg(cpu, isa, "x1"),
                    read_reg(cpu, isa, "x2"),
                    read_reg(cpu, isa, "x3"),
                    read_reg(cpu, isa, "x4"),
                    read_reg(cpu, isa, "x5"),
                ];
                if raw_x16 == ARM64_FASTTRAP_MACH_ABSOLUTE_TIME {
                    let ticks = cpu.icount.saturating_add(1);
                    set_mach_return(cpu, isa, ticks)?;
                    return Ok(None);
                }
                if raw_x16 == ARM64_FASTTRAP_SET_TSD_BASE {
                    self.tls_addr = args[0];
                    cpu.seg_bases.tpidr_el0 = args[0];
                    set_opt_reg(cpu, isa, "tpidrro_el0", args[0]);
                    set_opt_reg(cpu, isa, "TPIDRRO_EL0", args[0]);
                    set_opt_reg(cpu, isa, "tpidr_el0", args[0]);
                    set_opt_reg(cpu, isa, "TPIDR_EL0", args[0]);
                    set_mach_return(cpu, isa, 0)?;
                    return Ok(None);
                }
                let signed_x16 = raw_x16 as i64;
                if signed_x16 < 0 {
                    let ret =
                        mach_traps::dispatch_mach_trap(self, cpu, mmu, isa, signed_x16, &args)?;
                    set_mach_return(cpu, isa, ret)?;
                    return Ok(None);
                }
                let (bsd_num, bsd_args) = if raw_x16 == 0 {
                    let x6 = read_reg(cpu, isa, "x6");
                    (args[0], [args[1], args[2], args[3], args[4], args[5], x6])
                } else {
                    (raw_x16, args)
                };
                let outcome =
                    bsd_syscalls::dispatch_bsd(self, cpu, mmu, isa, bsd_num, &bsd_args, nondet)?;
                if let BsdOutcome::Exit(code) = outcome {
                    self.exit_code = Some(code);
                }
                set_bsd_return(cpu, isa, outcome)
            }
            other => Err(EmuExit::HostTrap(format!(
                "DarwinUserEnv does not support architecture {other:?}"
            ))),
        }
    }
}

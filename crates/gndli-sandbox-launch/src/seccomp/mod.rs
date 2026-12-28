// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pure-Rust classic-BPF (`seccomp-BPF`) filter builder for Linux `x86_64`, `aarch64`,
//! `riscv64`, 32-bit ARM (EABI), and 32-bit x86 (`i386`).
//!
//! Every emitted program validates `seccomp_data.arch` first (terminating the process with
//! `SECCOMP_RET_KILL_PROCESS` on mismatch to block compat-ABI bypasses), blocks the `x32`
//! syscall range (`nr >= 0x4000_0000`) on `x86_64`, denies privileged/high-risk syscalls with
//! `SECCOMP_RET_ERRNO(EPERM)` (and returns `ENOSYS` for `clone3` so glibc falls back to `clone`,
//! while denying `clone` with any `CLONE_NEW*` namespace flag), optionally blocks networking and
//! `execve`/`execveat`, and optionally denies `mmap`/`mprotect`/`pkey_mprotect` with simultaneous
//! `PROT_WRITE | PROT_EXEC` as well as `shmat` with `SHM_EXEC`.
//!
//! Syscall tables for every supported architecture are plain constants (see the `sys_*`
//! submodules) so filters for any target can be generated and unit-tested on any host; on the
//! matching Linux target every number is verified at compile time against `libc` wherever `libc`
//! exposes it.

#![forbid(unsafe_code)]

use core::mem::{offset_of, size_of};

use crate::error::SandboxError;

/// Assert at compile time that a hand-written syscall number matches `libc::SYS_*`.
#[cfg(all(
    target_os = "linux",
    any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "arm",
        target_arch = "x86"
    )
))]
macro_rules! assert_libc_nr {
    ($ours:ident, $libc:ident) => {
        const _: () = assert!($ours == libc::$libc as u32);
    };
}

pub mod sys_arm;
pub mod sys_generic;
pub mod sys_x86;
pub mod sys_x86_64;

/// Maximum instruction count accepted by the Linux classic-BPF verifier (`BPF_MAXINSNS`).
pub const BPF_MAX_INSNS: usize = 4096;

/// Classic-BPF load instruction class.
pub const BPF_LD: u16 = 0x00;
/// Classic-BPF ALU instruction class.
pub const BPF_ALU: u16 = 0x04;
/// Classic-BPF jump instruction class.
pub const BPF_JMP: u16 = 0x05;
/// Classic-BPF return instruction class.
pub const BPF_RET: u16 = 0x06;
/// Classic-BPF 32-bit word operand size.
pub const BPF_W: u16 = 0x00;
/// Classic-BPF absolute-offset addressing mode.
pub const BPF_ABS: u16 = 0x20;
/// Classic-BPF bitwise AND ALU operation.
pub const BPF_AND: u16 = 0x50;
/// Classic-BPF jump-if-equal opcode.
pub const BPF_JEQ: u16 = 0x10;
/// Classic-BPF jump-if-greater-or-equal (unsigned) opcode.
pub const BPF_JGE: u16 = 0x30;
/// Classic-BPF immediate constant source operand.
pub const BPF_K: u16 = 0x00;

/// Seccomp return action: terminate the entire process immediately.
pub const SECCOMP_RET_KILL_PROCESS: u32 = 0x8000_0000;
/// Seccomp return action: fail the syscall with the low-16-bit `errno`.
pub const SECCOMP_RET_ERRNO: u32 = 0x0005_0000;
/// Seccomp return action: allow the syscall to proceed.
pub const SECCOMP_RET_ALLOW: u32 = 0x7fff_0000;
/// Mask for the 16-bit data payload inside a seccomp return action.
pub const SECCOMP_RET_DATA: u32 = 0x0000_ffff;

/// ELF machine number for 32-bit x86 (`EM_386`, verified against `libc::EM_386` on Linux).
pub const EM_386: u32 = 3;
/// ELF machine number for 32-bit ARM (`EM_ARM`, verified against `libc::EM_ARM` on Linux).
pub const EM_ARM: u32 = 40;
/// ELF machine number for `x86_64` (`EM_X86_64`, verified against `libc::EM_X86_64` on Linux).
pub const EM_X86_64: u32 = 62;
/// ELF machine number for `aarch64` (`EM_AARCH64`, verified against `libc::EM_AARCH64`).
pub const EM_AARCH64: u32 = 183;
/// ELF machine number for RISC-V (`EM_RISCV`, verified against `libc::EM_RISCV` on Linux).
pub const EM_RISCV: u32 = 243;
/// Linux audit architecture 64-bit flag (`__AUDIT_ARCH_64BIT`).
const AUDIT_ARCH_64BIT: u32 = 0x8000_0000;
/// Linux audit architecture little-endian flag (`__AUDIT_ARCH_LE`).
const AUDIT_ARCH_LE: u32 = 0x4000_0000;

/// Linux `AUDIT_ARCH_X86_64`.
pub const AUDIT_ARCH_X86_64: u32 = EM_X86_64 | AUDIT_ARCH_64BIT | AUDIT_ARCH_LE;
/// Linux `AUDIT_ARCH_AARCH64`.
pub const AUDIT_ARCH_AARCH64: u32 = EM_AARCH64 | AUDIT_ARCH_64BIT | AUDIT_ARCH_LE;
/// Linux `AUDIT_ARCH_RISCV64`.
pub const AUDIT_ARCH_RISCV64: u32 = EM_RISCV | AUDIT_ARCH_64BIT | AUDIT_ARCH_LE;
/// Linux `AUDIT_ARCH_ARM` (32-bit little-endian ARM, EABI and OABI-compat).
pub const AUDIT_ARCH_ARM: u32 = EM_ARM | AUDIT_ARCH_LE;
/// Linux `AUDIT_ARCH_I386`.
pub const AUDIT_ARCH_I386: u32 = EM_386 | AUDIT_ARCH_LE;

/// Linux `x86_64` `x32` ABI syscall number bit (`__X32_SYSCALL_BIT`).
pub const X32_SYSCALL_BIT: u32 = 0x4000_0000;

/// Linux `EPERM` errno value (verified against `libc::EPERM` on Linux).
pub const ERRNO_EPERM: u16 = 1;
/// Linux `ENOSYS` errno value on every supported architecture (verified against `libc::ENOSYS`).
pub const ERRNO_ENOSYS: u16 = 38;
/// Linux `PROT_WRITE` flag (verified against `libc::PROT_WRITE` on Linux).
pub const PROT_WRITE_BIT: u32 = 0x2;
/// Linux `PROT_EXEC` flag (verified against `libc::PROT_EXEC` on Linux).
pub const PROT_EXEC_BIT: u32 = 0x4;
/// Combined `PROT_WRITE | PROT_EXEC` bitmask denied when `no_rwx` is enabled.
pub const PROT_WX_MASK: u32 = PROT_WRITE_BIT | PROT_EXEC_BIT;
/// Linux `SHM_RDONLY` flag for `shmat` (verified against `libc::SHM_RDONLY` on Linux).
pub const SHM_RDONLY_BIT: u32 = 0o10000;
/// Linux `SHM_EXEC` flag for `shmat` (verified against `libc::SHM_EXEC` on Linux).
pub const SHM_EXEC_BIT: u32 = 0o100000;

/// Linux `CLONE_NEWNS` flag (verified against `libc::CLONE_NEWNS` on Linux).
pub const CLONE_NEWNS_BIT: u32 = 0x0002_0000;
/// Linux `CLONE_NEWCGROUP` flag (verified against `libc::CLONE_NEWCGROUP` on Linux).
pub const CLONE_NEWCGROUP_BIT: u32 = 0x0200_0000;
/// Linux `CLONE_NEWUTS` flag (verified against `libc::CLONE_NEWUTS` on Linux).
pub const CLONE_NEWUTS_BIT: u32 = 0x0400_0000;
/// Linux `CLONE_NEWIPC` flag (verified against `libc::CLONE_NEWIPC` on Linux).
pub const CLONE_NEWIPC_BIT: u32 = 0x0800_0000;
/// Linux `CLONE_NEWUSER` flag (verified against `libc::CLONE_NEWUSER` on Linux).
pub const CLONE_NEWUSER_BIT: u32 = 0x1000_0000;
/// Linux `CLONE_NEWPID` flag (verified against `libc::CLONE_NEWPID` on Linux).
pub const CLONE_NEWPID_BIT: u32 = 0x2000_0000;
/// Linux `CLONE_NEWNET` flag (verified against `libc::CLONE_NEWNET` on Linux).
pub const CLONE_NEWNET_BIT: u32 = 0x4000_0000;
/// Combined `clone(2)` namespace-creation mask.
///
/// Deliberately omits `CLONE_NEWTIME` (`0x80`), which overlaps `CSIGNAL` in `clone(2)` and is
/// only valid in `unshare(2)`/`clone3(2)` (both already blocked).
pub const CLONE_NEW_NS_MASK: u32 = CLONE_NEWNS_BIT
    | CLONE_NEWCGROUP_BIT
    | CLONE_NEWUTS_BIT
    | CLONE_NEWIPC_BIT
    | CLONE_NEWUSER_BIT
    | CLONE_NEWPID_BIT
    | CLONE_NEWNET_BIT;

/// `ipc(2)` multiplexer call number selecting `shmat` (`SHMAT` in `linux/ipc.h`).
pub const IPC_CALL_SHMAT: u32 = 21;
/// Mask extracting the call number from the `ipc(2)` `call` argument (high 16 bits = version).
pub const IPC_CALL_MASK: u32 = 0x0000_ffff;

/// Argument index of `flags` in raw `SYS_clone` on every supported architecture.
const CLONE_FLAGS_ARG_INDEX: usize = 0;
/// Argument index of `prot` in `mmap`/`mmap2`, `mprotect`, and `pkey_mprotect`.
const PROT_ARG_INDEX: usize = 2;
/// Argument index of `shmflg` in `shmat`.
const SHMAT_FLG_ARG_INDEX: usize = 2;
/// Argument index of `call` in the `ipc(2)` multiplexer.
const IPC_CALL_ARG_INDEX: usize = 0;
/// Argument index of `shmflg` (`second`) in `ipc(SHMAT, shmid, shmflg, raddr, shmaddr)`.
const IPC_SHMAT_FLG_ARG_INDEX: usize = 2;
/// Number of syscall arguments stored in `struct seccomp_data`.
const SECCOMP_ARG_COUNT: usize = 6;
/// Number of BPF instructions inside a self-contained `push_deny_arg_any_bit` body.
const ARG_MASK_BLOCK_LEN: u8 = 5;
/// Number of BPF instructions inside the `no_rwx` `prot` inspection tail (excluding `RET ALLOW`).
const RWX_CHECK_BODY_LEN: u8 = 4;
/// Number of BPF instructions inside the `ipc(SHMAT, ..., SHM_EXEC)` inspection body.
const IPC_SHMAT_BLOCK_LEN: u8 = 8;
/// Forward jump from the `ipc` call-number check to the trailing `RET ALLOW`.
const IPC_NOT_SHMAT_SKIP: u8 = 4;

/// Kernel `struct sock_filter` classic-BPF instruction.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SockFilter {
    /// BPF opcode.
    pub code: u16,
    /// Forward jump offset when the condition is true.
    pub jt: u8,
    /// Forward jump offset when the condition is false.
    pub jf: u8,
    /// Generic 32-bit immediate constant or byte offset.
    pub k: u32,
}

impl SockFilter {
    /// Construct a non-branching BPF statement.
    #[must_use]
    pub const fn stmt(code: u16, k: u32) -> Self {
        Self {
            code,
            jt: 0,
            jf: 0,
            k,
        }
    }

    /// Construct a conditional BPF jump instruction.
    #[must_use]
    pub const fn jump(code: u16, k: u32, jt: u8, jf: u8) -> Self {
        Self { code, jt, jf, k }
    }
}

/// Kernel `struct seccomp_data` passed to every seccomp-BPF filter invocation.
///
/// Layout is verified at compile time against `libc::seccomp_data` in `linux_sys.rs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SeccompData {
    /// System call number.
    pub nr: i32,
    /// `AUDIT_ARCH_*` value indicating the calling ABI.
    pub arch: u32,
    /// CPU instruction pointer at the time of the syscall.
    pub instruction_pointer: u64,
    /// Up to six 64-bit syscall arguments.
    pub args: [u64; SECCOMP_ARG_COUNT],
}

/// Supported Linux target architectures for seccomp-BPF generation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetArch {
    /// 64-bit x86 (`x86_64`), with `x32` syscall-bit rejection enabled.
    X86_64,
    /// 64-bit ARM (`aarch64`, little-endian).
    Aarch64,
    /// 64-bit RISC-V (`riscv64`, little-endian, asm-generic syscall table).
    Riscv64,
    /// 32-bit ARM (EABI, little-endian); OABI-only multiplexers are denied defensively.
    Arm,
    /// 32-bit x86 (`i386`), including the `socketcall(2)`/`ipc(2)` multiplexers.
    X86,
}

impl TargetArch {
    /// Return the expected `AUDIT_ARCH_*` value for this architecture.
    #[must_use]
    pub const fn audit_arch(self) -> u32 {
        match self {
            Self::X86_64 => AUDIT_ARCH_X86_64,
            Self::Aarch64 => AUDIT_ARCH_AARCH64,
            Self::Riscv64 => AUDIT_ARCH_RISCV64,
            Self::Arm => AUDIT_ARCH_ARM,
            Self::X86 => AUDIT_ARCH_I386,
        }
    }

    /// Return the `x32` syscall-number threshold when the architecture has an `x32` ABI.
    #[must_use]
    pub const fn x32_syscall_bit(self) -> Option<u32> {
        match self {
            Self::X86_64 => Some(X32_SYSCALL_BIT),
            Self::Aarch64 | Self::Riscv64 | Self::Arm | Self::X86 => None,
        }
    }

    /// Return the built-in Linux [`SyscallTable`] for this architecture.
    #[must_use]
    pub const fn syscall_table(self) -> SyscallTable {
        match self {
            Self::X86_64 => sys_x86_64::TABLE,
            Self::Aarch64 | Self::Riscv64 => sys_generic::TABLE,
            Self::Arm => sys_arm::TABLE,
            Self::X86 => sys_x86::TABLE,
        }
    }

    /// Syscalls whose memory-protection arguments cannot be inspected by classic BPF and are
    /// therefore denied outright when `no_rwx` or `no_new_exec` is set (`i386`/ARM-OABI
    /// struct-pointer `old_mmap`, and the OABI-only `ipc(2)` multiplexer on ARM).
    #[must_use]
    pub const fn legacy_rwx_denied(self) -> &'static [u32] {
        match self {
            Self::X86 => sys_x86::LEGACY_RWX_DENIED,
            Self::Arm => sys_arm::LEGACY_RWX_DENIED,
            Self::X86_64 | Self::Aarch64 | Self::Riscv64 => &[],
        }
    }

    /// The `ipc(2)` multiplexer syscall number whose `SHMAT` call must be checked for
    /// `SHM_EXEC` when `no_rwx` or `no_new_exec` is set.
    #[must_use]
    pub const fn ipc_multiplexer(self) -> Option<u32> {
        match self {
            Self::X86 => Some(sys_x86::IPC),
            Self::X86_64 | Self::Aarch64 | Self::Riscv64 | Self::Arm => None,
        }
    }
}

/// Architecture-specific syscall numbers consumed by [`build_filter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SyscallTable {
    /// Syscalls always denied with `SECCOMP_RET_ERRNO(deny_errno)`.
    pub denied_base: &'static [u32],
    /// Networking syscalls denied when [`SeccompConfig::no_net`] is `true`.
    pub denied_net: &'static [u32],
    /// `execve`/`execveat` syscalls denied when [`SeccompConfig::no_exec`] is `true`.
    pub denied_exec: &'static [u32],
    /// `SYS_clone` number (filtered against [`CLONE_NEW_NS_MASK`] on `args[0]`).
    pub clone: u32,
    /// `SYS_clone3` number (returns `ENOSYS` so libc falls back to `clone`).
    pub clone3: u32,
    /// `SYS_mmap` number (`SYS_mmap2` on 32-bit ARM and `i386`).
    pub mmap: u32,
    /// `SYS_mprotect` number.
    pub mprotect: u32,
    /// `SYS_pkey_mprotect` number.
    pub pkey_mprotect: u32,
    /// `SYS_shmat` number (filtered against [`SHM_EXEC_BIT`] when `no_rwx` or `no_new_exec` is set).
    pub shmat: u32,
    /// `SYS_memfd_create` number (denied when `no_rwx` or `no_new_exec` is set).
    pub memfd_create: u32,
}

/// Policy toggles for [`build_filter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeccompConfig {
    /// Deny socket/network syscalls.
    pub no_net: bool,
    /// Deny `mmap`/`mprotect`/`pkey_mprotect` with `PROT_WRITE | PROT_EXEC`, `shmat` with
    /// `SHM_EXEC`, and `memfd_create`.
    pub no_rwx: bool,
    /// Deny `execve` and `execveat`.
    pub no_exec: bool,
    /// Deny any `PROT_EXEC` on `mmap`/`mprotect`/`pkey_mprotect` (blocking post-exec `RW -> RX`
    /// W^X transitions after dynamic linking completes), `shmat` with `SHM_EXEC`, and
    /// `memfd_create`. Also enables `PR_SET_MDWE(PR_MDWE_REFUSE_EXEC_GAIN)` where supported.
    pub no_new_exec: bool,
    /// `errno` returned for denied syscalls (default [`ERRNO_EPERM`]).
    pub deny_errno: u16,
}

impl Default for SeccompConfig {
    fn default() -> Self {
        Self {
            no_net: false,
            no_rwx: false,
            no_exec: false,
            no_new_exec: false,
            deny_errno: ERRNO_EPERM,
        }
    }
}

/// Byte offset of `SeccompData::arch`.
#[must_use]
pub const fn offset_arch() -> u32 {
    offset_of!(SeccompData, arch) as u32
}

/// Byte offset of `SeccompData::nr`.
#[must_use]
pub const fn offset_nr() -> u32 {
    offset_of!(SeccompData, nr) as u32
}

/// Byte offset of the low 32-bit word of `SeccompData::args[index]`.
///
/// # Panics
///
/// Panics if `index >= 6`.
#[must_use]
pub const fn offset_arg_low(index: usize) -> u32 {
    assert!(index < SECCOMP_ARG_COUNT, "seccomp arg index out of range");
    let base = offset_of!(SeccompData, args) + index * size_of::<u64>();
    #[cfg(target_endian = "little")]
    let word = base;
    #[cfg(target_endian = "big")]
    let word = base + size_of::<u32>();
    word as u32
}

/// Build a `SECCOMP_RET_ERRNO` return value for `errno`.
#[must_use]
pub const fn ret_errno(errno: u16) -> u32 {
    SECCOMP_RET_ERRNO | ((errno as u32) & SECCOMP_RET_DATA)
}

/// Build a deterministic classic-BPF seccomp filter for `arch`, `table`, and `cfg`.
///
/// Each denied syscall emits a self-contained two-instruction `JEQ` + `RET` pair so forward
/// branch offsets never approach the 8-bit `jt`/`jf` limit regardless of denylist length.
pub fn build_filter(
    arch: TargetArch,
    table: &SyscallTable,
    cfg: &SeccompConfig,
) -> Result<Vec<SockFilter>, SandboxError> {
    if cfg.deny_errno == 0 {
        return Err(SandboxError::SeccompBuild(
            "deny_errno must be non-zero".to_string(),
        ));
    }
    let deny_action = ret_errno(cfg.deny_errno);
    let ld_w_abs = BPF_LD | BPF_W | BPF_ABS;
    let jeq_k = BPF_JMP | BPF_JEQ | BPF_K;
    let jge_k = BPF_JMP | BPF_JGE | BPF_K;
    let and_k = BPF_ALU | BPF_AND | BPF_K;
    let ret_k = BPF_RET | BPF_K;

    // 1. Validate calling ABI architecture before inspecting any syscall number,
    //    then load `nr` into the accumulator.
    let mut prog = vec![
        SockFilter::stmt(ld_w_abs, offset_arch()),
        SockFilter::jump(jeq_k, arch.audit_arch(), 1, 0),
        SockFilter::stmt(ret_k, SECCOMP_RET_KILL_PROCESS),
        SockFilter::stmt(ld_w_abs, offset_nr()),
    ];

    // 2. Block the x32 ABI bit on x86_64.
    if let Some(x32_bit) = arch.x32_syscall_bit() {
        prog.push(SockFilter::jump(jge_k, x32_bit, 0, 1));
        prog.push(SockFilter::stmt(ret_k, deny_action));
    }

    // 3. Emit unconditional syscall denials (accumulator still holds `nr`).
    push_denylist(&mut prog, table.denied_base, deny_action);
    if cfg.no_net {
        push_denylist(&mut prog, table.denied_net, deny_action);
    }
    if cfg.no_exec {
        push_denylist(&mut prog, table.denied_exec, deny_action);
    }

    // 4. Block namespace creation via `clone3` (`ENOSYS` so glibc >= 2.34 falls back to `clone`)
    //    and `clone(CLONE_NEW*)` (`EPERM`). Classic BPF cannot dereference `clone3`'s struct ptr.
    prog.push(SockFilter::jump(jeq_k, table.clone3, 0, 1));
    prog.push(SockFilter::stmt(ret_k, ret_errno(ERRNO_ENOSYS)));
    push_deny_arg_any_bit(
        &mut prog,
        table.clone,
        CLONE_FLAGS_ARG_INDEX,
        CLONE_NEW_NS_MASK,
        deny_action,
    );

    // 5. Optionally deny `memfd_create`, `shmat(..., SHM_EXEC)` (preventing dual-mapped RW/RX
    //    memory aliases), and either any `PROT_EXEC` (`no_new_exec`, closing post-exec W^X
    //    `RW -> RX` transitions) or simultaneous `PROT_WRITE | PROT_EXEC` (`no_rwx`) on
    //    `mmap`/`mprotect`/`pkey_mprotect`.
    if cfg.no_rwx || cfg.no_new_exec {
        push_denylist(&mut prog, arch.legacy_rwx_denied(), deny_action);
        if let Some(ipc_nr) = arch.ipc_multiplexer() {
            push_deny_ipc_shmat_exec(&mut prog, ipc_nr, deny_action);
        }
        prog.push(SockFilter::jump(jeq_k, table.memfd_create, 0, 1));
        prog.push(SockFilter::stmt(ret_k, deny_action));
        push_deny_arg_any_bit(
            &mut prog,
            table.shmat,
            SHMAT_FLG_ARG_INDEX,
            SHM_EXEC_BIT,
            deny_action,
        );
        prog.push(SockFilter::jump(jeq_k, table.mmap, 2, 0));
        prog.push(SockFilter::jump(jeq_k, table.mprotect, 1, 0));
        prog.push(SockFilter::jump(
            jeq_k,
            table.pkey_mprotect,
            0,
            RWX_CHECK_BODY_LEN,
        ));
        prog.push(SockFilter::stmt(ld_w_abs, offset_arg_low(PROT_ARG_INDEX)));
        if cfg.no_new_exec {
            prog.push(SockFilter::stmt(and_k, PROT_EXEC_BIT));
            prog.push(SockFilter::jump(jeq_k, 0, 1, 0));
        } else {
            prog.push(SockFilter::stmt(and_k, PROT_WX_MASK));
            prog.push(SockFilter::jump(jeq_k, PROT_WX_MASK, 0, 1));
        }
        prog.push(SockFilter::stmt(ret_k, deny_action));
    }

    // 6. Default allow for remaining syscalls (further constrained by Landlock).
    prog.push(SockFilter::stmt(ret_k, SECCOMP_RET_ALLOW));

    if prog.len() > BPF_MAX_INSNS || u16::try_from(prog.len()).is_err() {
        return Err(SandboxError::SeccompBuild(format!(
            "filter length {} exceeds BPF_MAXINSNS ({BPF_MAX_INSNS})",
            prog.len()
        )));
    }
    Ok(prog)
}

fn push_denylist(prog: &mut Vec<SockFilter>, syscalls: &[u32], deny_action: u32) {
    let jeq_k = BPF_JMP | BPF_JEQ | BPF_K;
    let ret_k = BPF_RET | BPF_K;
    for &nr in syscalls {
        prog.push(SockFilter::jump(jeq_k, nr, 0, 1));
        prog.push(SockFilter::stmt(ret_k, deny_action));
    }
}

/// Emit a self-contained check for `syscall_nr`: when `nr` matches, deny if
/// `(args[arg_index] as u32 & mask) != 0` and immediately allow otherwise; when `nr` does not
/// match, jump cleanly past the block leaving `nr` intact in the accumulator.
fn push_deny_arg_any_bit(
    prog: &mut Vec<SockFilter>,
    syscall_nr: u32,
    arg_index: usize,
    mask: u32,
    deny_action: u32,
) {
    let ld_w_abs = BPF_LD | BPF_W | BPF_ABS;
    let and_k = BPF_ALU | BPF_AND | BPF_K;
    let jeq_k = BPF_JMP | BPF_JEQ | BPF_K;
    let ret_k = BPF_RET | BPF_K;
    prog.push(SockFilter::jump(jeq_k, syscall_nr, 0, ARG_MASK_BLOCK_LEN));
    prog.push(SockFilter::stmt(ld_w_abs, offset_arg_low(arg_index)));
    prog.push(SockFilter::stmt(and_k, mask));
    prog.push(SockFilter::jump(jeq_k, 0, 1, 0));
    prog.push(SockFilter::stmt(ret_k, deny_action));
    prog.push(SockFilter::stmt(ret_k, SECCOMP_RET_ALLOW));
}

/// Emit a self-contained check for the `i386` `ipc(2)` multiplexer: deny
/// `ipc(SHMAT, shmid, shmflg, ...)` when `shmflg & SHM_EXEC != 0`, allow every other `ipc`
/// call, and jump cleanly past the block (accumulator still holding `nr`) for other syscalls.
fn push_deny_ipc_shmat_exec(prog: &mut Vec<SockFilter>, ipc_nr: u32, deny_action: u32) {
    let ld_w_abs = BPF_LD | BPF_W | BPF_ABS;
    let and_k = BPF_ALU | BPF_AND | BPF_K;
    let jeq_k = BPF_JMP | BPF_JEQ | BPF_K;
    let ret_k = BPF_RET | BPF_K;
    prog.push(SockFilter::jump(jeq_k, ipc_nr, 0, IPC_SHMAT_BLOCK_LEN));
    prog.push(SockFilter::stmt(
        ld_w_abs,
        offset_arg_low(IPC_CALL_ARG_INDEX),
    ));
    prog.push(SockFilter::stmt(and_k, IPC_CALL_MASK));
    prog.push(SockFilter::jump(
        jeq_k,
        IPC_CALL_SHMAT,
        0,
        IPC_NOT_SHMAT_SKIP,
    ));
    prog.push(SockFilter::stmt(
        ld_w_abs,
        offset_arg_low(IPC_SHMAT_FLG_ARG_INDEX),
    ));
    prog.push(SockFilter::stmt(and_k, SHM_EXEC_BIT));
    prog.push(SockFilter::jump(jeq_k, 0, 1, 0));
    prog.push(SockFilter::stmt(ret_k, deny_action));
    prog.push(SockFilter::stmt(ret_k, SECCOMP_RET_ALLOW));
}

/// Return the [`TargetArch`] matching the current compilation target, if supported.
#[must_use]
pub const fn host_target_arch() -> Option<TargetArch> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        Some(TargetArch::X86_64)
    }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        Some(TargetArch::Aarch64)
    }
    #[cfg(all(target_os = "linux", target_arch = "riscv64"))]
    {
        Some(TargetArch::Riscv64)
    }
    #[cfg(all(target_os = "linux", target_arch = "arm"))]
    {
        Some(TargetArch::Arm)
    }
    #[cfg(all(target_os = "linux", target_arch = "x86"))]
    {
        Some(TargetArch::X86)
    }
    #[cfg(not(all(
        target_os = "linux",
        any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "riscv64",
            target_arch = "arm",
            target_arch = "x86"
        )
    )))]
    {
        None
    }
}

/// Return the host Linux [`SyscallTable`] on supported targets.
#[cfg(all(
    target_os = "linux",
    any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "arm",
        target_arch = "x86"
    )
))]
#[must_use]
pub const fn host_syscall_table() -> SyscallTable {
    #[cfg(target_arch = "x86_64")]
    {
        TargetArch::X86_64.syscall_table()
    }
    #[cfg(target_arch = "aarch64")]
    {
        TargetArch::Aarch64.syscall_table()
    }
    #[cfg(target_arch = "riscv64")]
    {
        TargetArch::Riscv64.syscall_table()
    }
    #[cfg(target_arch = "arm")]
    {
        TargetArch::Arm.syscall_table()
    }
    #[cfg(target_arch = "x86")]
    {
        TargetArch::X86.syscall_table()
    }
}

/// Build the seccomp-BPF program for the current compilation target.
pub fn build_host_filter(cfg: &SeccompConfig) -> Result<Vec<SockFilter>, SandboxError> {
    let arch = host_target_arch().ok_or(SandboxError::UnsupportedPlatform {
        detail: "seccomp-BPF requires Linux x86_64, aarch64, riscv64, arm, or x86",
    })?;
    build_filter(arch, &arch.syscall_table(), cfg)
}

#[cfg(test)]
mod tests;

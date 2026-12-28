// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pure-Rust classic-BPF (`seccomp-BPF`) filter builder for Linux `x86_64` and `aarch64`.
//!
//! Every emitted program validates `seccomp_data.arch` first (terminating the process with
//! `SECCOMP_RET_KILL_PROCESS` on mismatch to block compat-ABI bypasses), blocks the `x32`
//! syscall range (`nr >= 0x4000_0000`) on `x86_64`, denies privileged/high-risk syscalls with
//! `SECCOMP_RET_ERRNO(EPERM)` (and returns `ENOSYS` for `clone3` so glibc falls back to `clone`,
//! while denying `clone` with any `CLONE_NEW*` namespace flag), optionally blocks networking and
//! `execve`/`execveat`, and optionally denies `mmap`/`mprotect`/`pkey_mprotect` with simultaneous
//! `PROT_WRITE | PROT_EXEC` as well as `shmat` with `SHM_EXEC`.

#![forbid(unsafe_code)]

use core::mem::{offset_of, size_of};

use crate::error::SandboxError;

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

/// ELF machine number for `x86_64` (`EM_X86_64`).
const EM_X86_64: u32 = 62;
/// ELF machine number for `aarch64` (`EM_AARCH64`).
const EM_AARCH64: u32 = 183;
/// Linux audit architecture 64-bit flag (`__AUDIT_ARCH_64BIT`).
const AUDIT_ARCH_64BIT: u32 = 0x8000_0000;
/// Linux audit architecture little-endian flag (`__AUDIT_ARCH_LE`).
const AUDIT_ARCH_LE: u32 = 0x4000_0000;

/// Linux `AUDIT_ARCH_X86_64`.
pub const AUDIT_ARCH_X86_64: u32 = EM_X86_64 | AUDIT_ARCH_64BIT | AUDIT_ARCH_LE;
/// Linux `AUDIT_ARCH_AARCH64`.
pub const AUDIT_ARCH_AARCH64: u32 = EM_AARCH64 | AUDIT_ARCH_64BIT | AUDIT_ARCH_LE;

/// Linux `x86_64` `x32` ABI syscall number bit (`__X32_SYSCALL_BIT`).
pub const X32_SYSCALL_BIT: u32 = 0x4000_0000;

/// Linux `EPERM` errno value (verified against `libc::EPERM` on Linux).
pub const ERRNO_EPERM: u16 = 1;
/// Linux `ENOSYS` errno value on `x86_64`/`aarch64` (verified against `libc::ENOSYS` on Linux).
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

/// Argument index of `flags` in raw `SYS_clone` on `x86_64` and `aarch64`.
const CLONE_FLAGS_ARG_INDEX: usize = 0;
/// Argument index of `prot` in `mmap`, `mprotect`, and `pkey_mprotect`.
const PROT_ARG_INDEX: usize = 2;
/// Argument index of `shmflg` in `shmat`.
const SHMAT_FLG_ARG_INDEX: usize = 2;
/// Number of syscall arguments stored in `struct seccomp_data`.
const SECCOMP_ARG_COUNT: usize = 6;
/// Number of BPF instructions inside a self-contained `push_deny_arg_any_bit` body.
const ARG_MASK_BLOCK_LEN: u8 = 5;
/// Number of BPF instructions inside the `no_rwx` `prot` inspection tail (excluding `RET ALLOW`).
const RWX_CHECK_BODY_LEN: u8 = 4;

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
}

impl TargetArch {
    /// Return the expected `AUDIT_ARCH_*` value for this architecture.
    #[must_use]
    pub const fn audit_arch(self) -> u32 {
        match self {
            Self::X86_64 => AUDIT_ARCH_X86_64,
            Self::Aarch64 => AUDIT_ARCH_AARCH64,
        }
    }

    /// Return the `x32` syscall-number threshold when the architecture has an `x32` ABI.
    #[must_use]
    pub const fn x32_syscall_bit(self) -> Option<u32> {
        match self {
            Self::X86_64 => Some(X32_SYSCALL_BIT),
            Self::Aarch64 => None,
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
    /// `SYS_mmap` number.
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
    /// `memfd_create`.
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

/// Linux `aarch64` `__NR_kexec_file_load` (omitted from `libc` 0.2.192's `musl/b64/aarch64`).
#[cfg(all(target_os = "linux", target_arch = "aarch64", target_env = "musl"))]
const SYS_KEXEC_FILE_LOAD_NR: u32 = 294;

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64"),
    not(all(target_arch = "aarch64", target_env = "musl"))
))]
const SYS_KEXEC_FILE_LOAD_NR: u32 = libc::SYS_kexec_file_load as u32;

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
const HOST_DENIED_BASE: &[u32] = &[
    libc::SYS_ptrace as u32,
    libc::SYS_process_vm_readv as u32,
    libc::SYS_process_vm_writev as u32,
    libc::SYS_process_madvise as u32,
    libc::SYS_pidfd_getfd as u32,
    libc::SYS_kcmp as u32,
    libc::SYS_kexec_load as u32,
    SYS_KEXEC_FILE_LOAD_NR,
    libc::SYS_bpf as u32,
    libc::SYS_perf_event_open as u32,
    libc::SYS_userfaultfd as u32,
    libc::SYS_io_uring_setup as u32,
    libc::SYS_io_uring_enter as u32,
    libc::SYS_io_uring_register as u32,
    libc::SYS_mount as u32,
    libc::SYS_umount2 as u32,
    libc::SYS_pivot_root as u32,
    libc::SYS_chroot as u32,
    libc::SYS_open_tree as u32,
    libc::SYS_move_mount as u32,
    libc::SYS_fsopen as u32,
    libc::SYS_fsconfig as u32,
    libc::SYS_fsmount as u32,
    libc::SYS_fspick as u32,
    libc::SYS_mount_setattr as u32,
    libc::SYS_unshare as u32,
    libc::SYS_setns as u32,
    libc::SYS_init_module as u32,
    libc::SYS_finit_module as u32,
    libc::SYS_delete_module as u32,
    libc::SYS_keyctl as u32,
    libc::SYS_add_key as u32,
    libc::SYS_request_key as u32,
    libc::SYS_reboot as u32,
    libc::SYS_swapon as u32,
    libc::SYS_swapoff as u32,
    libc::SYS_acct as u32,
    libc::SYS_quotactl as u32,
    libc::SYS_quotactl_fd as u32,
    libc::SYS_syslog as u32,
    libc::SYS_open_by_handle_at as u32,
    libc::SYS_name_to_handle_at as u32,
    libc::SYS_personality as u32,
    #[cfg(target_arch = "x86_64")]
    {
        libc::SYS_iopl as u32
    },
    #[cfg(target_arch = "x86_64")]
    {
        libc::SYS_ioperm as u32
    },
    #[cfg(target_arch = "x86_64")]
    {
        libc::SYS_modify_ldt as u32
    },
];

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
const HOST_DENIED_NET: &[u32] = &[
    libc::SYS_socket as u32,
    libc::SYS_socketpair as u32,
    libc::SYS_connect as u32,
    libc::SYS_bind as u32,
    libc::SYS_listen as u32,
    libc::SYS_accept as u32,
    libc::SYS_accept4 as u32,
    libc::SYS_sendto as u32,
    libc::SYS_sendmsg as u32,
    libc::SYS_sendmmsg as u32,
    libc::SYS_recvfrom as u32,
    libc::SYS_recvmsg as u32,
    libc::SYS_recvmmsg as u32,
    libc::SYS_setsockopt as u32,
    libc::SYS_getsockopt as u32,
    libc::SYS_shutdown as u32,
];

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
const HOST_DENIED_EXEC: &[u32] = &[libc::SYS_execve as u32, libc::SYS_execveat as u32];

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
    #[cfg(not(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )))]
    {
        None
    }
}

/// Return the host Linux [`SyscallTable`] on supported targets (`x86_64`, `aarch64`).
#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[must_use]
pub const fn host_syscall_table() -> SyscallTable {
    SyscallTable {
        denied_base: HOST_DENIED_BASE,
        denied_net: HOST_DENIED_NET,
        denied_exec: HOST_DENIED_EXEC,
        clone: libc::SYS_clone as u32,
        clone3: libc::SYS_clone3 as u32,
        mmap: libc::SYS_mmap as u32,
        mprotect: libc::SYS_mprotect as u32,
        pkey_mprotect: libc::SYS_pkey_mprotect as u32,
        shmat: libc::SYS_shmat as u32,
        memfd_create: libc::SYS_memfd_create as u32,
    }
}

/// Build the seccomp-BPF program for the current compilation target.
pub fn build_host_filter(cfg: &SeccompConfig) -> Result<Vec<SockFilter>, SandboxError> {
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    {
        let arch = host_target_arch().ok_or(SandboxError::UnsupportedPlatform {
            detail: "seccomp-BPF requires Linux x86_64 or aarch64",
        })?;
        let table = host_syscall_table();
        build_filter(arch, &table, cfg)
    }
    #[cfg(not(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )))]
    {
        let _unused = cfg;
        Err(SandboxError::UnsupportedPlatform {
            detail: "seccomp-BPF requires Linux x86_64 or aarch64",
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PROT_NONE_BIT: u32 = 0;
    const PROT_READ_BIT: u32 = 1;
    const PROT_GROWSDOWN_BIT: u32 = 0x0100_0000;
    const AUDIT_ARCH_I386: u32 = 3 | AUDIT_ARCH_LE;

    /// Minimal safe classic-BPF evaluator matching the subset emitted by [`build_filter`].
    fn eval_bpf(prog: &[SockFilter], data: &SeccompData) -> u32 {
        let mut pc = 0usize;
        let mut acc = 0u32;
        let ld_w_abs = BPF_LD | BPF_W | BPF_ABS;
        let jeq_k = BPF_JMP | BPF_JEQ | BPF_K;
        let jge_k = BPF_JMP | BPF_JGE | BPF_K;
        let and_k = BPF_ALU | BPF_AND | BPF_K;
        let ret_k = BPF_RET | BPF_K;

        while pc < prog.len() {
            let insn = prog[pc];
            pc += 1;
            if insn.code == ld_w_abs {
                acc = read_data_word(data, insn.k);
            } else if insn.code == and_k {
                acc &= insn.k;
            } else if insn.code == jeq_k {
                pc += usize::from(if acc == insn.k { insn.jt } else { insn.jf });
            } else if insn.code == jge_k {
                pc += usize::from(if acc >= insn.k { insn.jt } else { insn.jf });
            } else if insn.code == ret_k {
                return insn.k;
            } else {
                panic!("unexpected BPF opcode {:#x}", insn.code);
            }
        }
        panic!("BPF program fell off the end without RET");
    }

    fn read_data_word(data: &SeccompData, offset: u32) -> u32 {
        if offset == offset_nr() {
            return data.nr as u32;
        }
        if offset == offset_arch() {
            return data.arch;
        }
        for (idx, &arg) in data.args.iter().enumerate() {
            if offset == offset_arg_low(idx) {
                return arg as u32;
            }
        }
        panic!("unexpected seccomp_data offset {offset}");
    }

    fn sample_table() -> SyscallTable {
        SyscallTable {
            denied_base: &[101, 272],
            denied_net: &[41, 42],
            denied_exec: &[59, 322],
            clone: 56,
            clone3: 435,
            mmap: 9,
            mprotect: 10,
            pkey_mprotect: 329,
            shmat: 30,
            memfd_create: 319,
        }
    }

    #[test]
    fn arch_check_is_first_and_x32_is_blocked_on_x86_64() {
        let table = sample_table();
        let cfg = SeccompConfig {
            no_net: true,
            no_rwx: true,
            no_exec: false,
            no_new_exec: false,
            deny_errno: ERRNO_EPERM,
        };
        let prog = build_filter(TargetArch::X86_64, &table, &cfg).unwrap();
        assert_eq!(
            prog[0],
            SockFilter::stmt(BPF_LD | BPF_W | BPF_ABS, offset_arch())
        );
        assert_eq!(
            prog[1],
            SockFilter::jump(BPF_JMP | BPF_JEQ | BPF_K, AUDIT_ARCH_X86_64, 1, 0)
        );
        assert_eq!(
            prog[2],
            SockFilter::stmt(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS)
        );

        // Compat i386 and aarch64 architectures are killed immediately.
        for bad_arch in [AUDIT_ARCH_I386, AUDIT_ARCH_AARCH64, 0] {
            let d = SeccompData {
                nr: 0,
                arch: bad_arch,
                ..SeccompData::default()
            };
            assert_eq!(eval_bpf(&prog, &d), SECCOMP_RET_KILL_PROCESS);
        }

        // x32 syscall bit and negative syscall numbers are blocked with EPERM.
        for x32_nr in [X32_SYSCALL_BIT, X32_SYSCALL_BIT | 39, u32::MAX] {
            let d = SeccompData {
                nr: x32_nr as i32,
                arch: AUDIT_ARCH_X86_64,
                ..SeccompData::default()
            };
            assert_eq!(eval_bpf(&prog, &d), ret_errno(ERRNO_EPERM));
        }

        // Normal benign syscall and execve (when no_exec = false) are allowed.
        for ok_nr in [0, 1, 59] {
            let d = SeccompData {
                nr: ok_nr,
                arch: AUDIT_ARCH_X86_64,
                ..SeccompData::default()
            };
            assert_eq!(eval_bpf(&prog, &d), SECCOMP_RET_ALLOW);
        }

        // Base and net denylists return EPERM.
        for bad_nr in [101, 272, 41, 42] {
            let d = SeccompData {
                nr: bad_nr,
                arch: AUDIT_ARCH_X86_64,
                ..SeccompData::default()
            };
            assert_eq!(eval_bpf(&prog, &d), ret_errno(ERRNO_EPERM));
        }
    }

    #[test]
    fn no_rwx_blocks_only_simultaneous_write_and_exec() {
        let table = sample_table();
        let cfg = SeccompConfig {
            no_net: false,
            no_rwx: true,
            no_exec: true,
            no_new_exec: false,
            deny_errno: ERRNO_EPERM,
        };
        let prog = build_filter(TargetArch::Aarch64, &table, &cfg).unwrap();

        // Aarch64 rejects x86_64 arch and has no x32 guard.
        assert_eq!(
            eval_bpf(
                &prog,
                &SeccompData {
                    nr: 0,
                    arch: AUDIT_ARCH_X86_64,
                    ..SeccompData::default()
                }
            ),
            SECCOMP_RET_KILL_PROCESS
        );
        assert_eq!(
            eval_bpf(
                &prog,
                &SeccompData {
                    nr: 59,
                    arch: AUDIT_ARCH_AARCH64,
                    ..SeccompData::default()
                }
            ),
            ret_errno(ERRNO_EPERM)
        );
        assert_eq!(
            eval_bpf(
                &prog,
                &SeccompData {
                    nr: 41,
                    arch: AUDIT_ARCH_AARCH64,
                    ..SeccompData::default()
                }
            ),
            SECCOMP_RET_ALLOW
        );

        let allowed_prots = [
            PROT_NONE_BIT,
            PROT_READ_BIT,
            PROT_WRITE_BIT,
            PROT_EXEC_BIT,
            PROT_READ_BIT | PROT_WRITE_BIT,
            PROT_READ_BIT | PROT_EXEC_BIT,
        ];
        let denied_prots = [
            PROT_WRITE_BIT | PROT_EXEC_BIT,
            PROT_READ_BIT | PROT_WRITE_BIT | PROT_EXEC_BIT,
            PROT_WRITE_BIT | PROT_EXEC_BIT | PROT_GROWSDOWN_BIT,
        ];
        for nr in [table.mmap, table.mprotect, table.pkey_mprotect] {
            for prot in allowed_prots {
                let mut args = [0u64; SECCOMP_ARG_COUNT];
                args[PROT_ARG_INDEX] = u64::from(prot);
                let d = SeccompData {
                    nr: nr as i32,
                    arch: AUDIT_ARCH_AARCH64,
                    instruction_pointer: 0,
                    args,
                };
                assert_eq!(
                    eval_bpf(&prog, &d),
                    SECCOMP_RET_ALLOW,
                    "nr={nr} prot={prot:#x}"
                );
            }
            for prot in denied_prots {
                let mut args = [0u64; SECCOMP_ARG_COUNT];
                args[PROT_ARG_INDEX] = u64::from(prot);
                let d = SeccompData {
                    nr: nr as i32,
                    arch: AUDIT_ARCH_AARCH64,
                    instruction_pointer: 0,
                    args,
                };
                assert_eq!(
                    eval_bpf(&prog, &d),
                    ret_errno(ERRNO_EPERM),
                    "nr={nr} prot={prot:#x}"
                );
            }
        }
        // `shmat` denies any `SHM_EXEC` while allowing non-exec and `SHM_RDONLY`.
        for ok_flg in [0u32, SHM_RDONLY_BIT] {
            let mut args = [0u64; SECCOMP_ARG_COUNT];
            args[SHMAT_FLG_ARG_INDEX] = u64::from(ok_flg);
            let d = SeccompData {
                nr: table.shmat as i32,
                arch: AUDIT_ARCH_AARCH64,
                instruction_pointer: 0,
                args,
            };
            assert_eq!(eval_bpf(&prog, &d), SECCOMP_RET_ALLOW, "shmflg={ok_flg:#o}");
        }
        for bad_flg in [SHM_EXEC_BIT, SHM_EXEC_BIT | SHM_RDONLY_BIT] {
            let mut args = [0u64; SECCOMP_ARG_COUNT];
            args[SHMAT_FLG_ARG_INDEX] = u64::from(bad_flg);
            let d = SeccompData {
                nr: table.shmat as i32,
                arch: AUDIT_ARCH_AARCH64,
                instruction_pointer: 0,
                args,
            };
            assert_eq!(
                eval_bpf(&prog, &d),
                ret_errno(ERRNO_EPERM),
                "shmflg={bad_flg:#o}"
            );
        }
    }

    #[test]
    fn clone_new_namespaces_denied_and_clone3_returns_enosys() {
        let table = sample_table();
        let prog = build_filter(TargetArch::X86_64, &table, &SeccompConfig::default()).unwrap();

        let c3 = SeccompData {
            nr: table.clone3 as i32,
            arch: AUDIT_ARCH_X86_64,
            ..SeccompData::default()
        };
        assert_eq!(eval_bpf(&prog, &c3), ret_errno(ERRNO_ENOSYS));

        for ns_bit in [
            CLONE_NEWNS_BIT,
            CLONE_NEWCGROUP_BIT,
            CLONE_NEWUTS_BIT,
            CLONE_NEWIPC_BIT,
            CLONE_NEWUSER_BIT,
            CLONE_NEWPID_BIT,
            CLONE_NEWNET_BIT,
        ] {
            let mut args = [0u64; SECCOMP_ARG_COUNT];
            args[CLONE_FLAGS_ARG_INDEX] = u64::from(ns_bit | 17);
            let d = SeccompData {
                nr: table.clone as i32,
                arch: AUDIT_ARCH_X86_64,
                instruction_pointer: 0,
                args,
            };
            assert_eq!(
                eval_bpf(&prog, &d),
                ret_errno(ERRNO_EPERM),
                "bit={ns_bit:#x}"
            );
        }

        // Ordinary thread/fork flags and CSIGNAL bit 0x80 (not CLONE_NEWTIME in clone(2)) pass.
        const THREAD_FLAGS: u32 = 0x0001_0f00;
        const CSIGNAL_HIGH_BIT: u32 = 0x80;
        for ok_flags in [0u32, 17, CSIGNAL_HIGH_BIT, THREAD_FLAGS] {
            let mut args = [0u64; SECCOMP_ARG_COUNT];
            args[CLONE_FLAGS_ARG_INDEX] = u64::from(ok_flags);
            let d = SeccompData {
                nr: table.clone as i32,
                arch: AUDIT_ARCH_X86_64,
                instruction_pointer: 0,
                args,
            };
            assert_eq!(
                eval_bpf(&prog, &d),
                SECCOMP_RET_ALLOW,
                "flags={ok_flags:#x}"
            );
        }

        // With `no_rwx = false`, `shmat(SHM_EXEC)` is not blocked.
        let mut shm_args = [0u64; SECCOMP_ARG_COUNT];
        shm_args[SHMAT_FLG_ARG_INDEX] = u64::from(SHM_EXEC_BIT);
        assert_eq!(
            eval_bpf(
                &prog,
                &SeccompData {
                    nr: table.shmat as i32,
                    arch: AUDIT_ARCH_X86_64,
                    instruction_pointer: 0,
                    args: shm_args,
                }
            ),
            SECCOMP_RET_ALLOW
        );
    }

    #[test]
    fn zero_errno_is_rejected() {
        let cfg = SeccompConfig {
            deny_errno: 0,
            ..SeccompConfig::default()
        };
        assert!(build_filter(TargetArch::X86_64, &sample_table(), &cfg).is_err());
    }

    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    #[test]
    fn host_filter_fits_verifier_and_covers_required_syscalls() {
        let cfg = SeccompConfig {
            no_net: true,
            no_rwx: true,
            no_exec: false,
            no_new_exec: false,
            deny_errno: ERRNO_EPERM,
        };
        let prog = build_host_filter(&cfg).unwrap();
        assert!(prog.len() < BPF_MAX_INSNS);
        let arch = host_target_arch().unwrap().audit_arch();
        for nr in [
            libc::SYS_ptrace,
            libc::SYS_unshare,
            libc::SYS_bpf,
            libc::SYS_io_uring_setup,
            libc::SYS_socket,
            libc::SYS_connect,
            libc::SYS_recvfrom,
            libc::SYS_recvmsg,
            libc::SYS_recvmmsg,
            libc::SYS_setsockopt,
            libc::SYS_getsockopt,
            libc::SYS_shutdown,
            libc::SYS_quotactl_fd,
            libc::SYS_process_madvise,
            libc::SYS_kcmp,
            libc::SYS_syslog,
            libc::SYS_open_by_handle_at,
            libc::SYS_personality,
        ] {
            let d = SeccompData {
                nr: nr as i32,
                arch,
                ..SeccompData::default()
            };
            assert_eq!(eval_bpf(&prog, &d), ret_errno(ERRNO_EPERM), "nr={nr}");
        }
        let kexec_d = SeccompData {
            nr: SYS_KEXEC_FILE_LOAD_NR as i32,
            arch,
            ..SeccompData::default()
        };
        assert_eq!(eval_bpf(&prog, &kexec_d), ret_errno(ERRNO_EPERM));
    }
}

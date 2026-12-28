// SPDX-License-Identifier: MIT OR Apache-2.0
//! Linux 32-bit x86 (`i386`) syscall numbers consumed by the seccomp-BPF filter builder.
//!
//! Values are plain constants so filters for this architecture can be built and tested on
//! any host; on the matching Linux target each number exposed by `libc` is verified at
//! compile time.

#![forbid(unsafe_code)]

use super::SyscallTable;

/// `__NR_ptrace`.
pub const PTRACE: u32 = 26;
/// `__NR_process_vm_readv`.
pub const PROCESS_VM_READV: u32 = 347;
/// `__NR_process_vm_writev`.
pub const PROCESS_VM_WRITEV: u32 = 348;
/// `__NR_process_madvise`.
pub const PROCESS_MADVISE: u32 = 440;
/// `__NR_pidfd_getfd`.
pub const PIDFD_GETFD: u32 = 438;
/// `__NR_kcmp`.
pub const KCMP: u32 = 349;
/// `__NR_kexec_load`.
pub const KEXEC_LOAD: u32 = 283;
/// `__NR_bpf`.
pub const BPF: u32 = 357;
/// `__NR_perf_event_open`.
pub const PERF_EVENT_OPEN: u32 = 336;
/// `__NR_userfaultfd`.
pub const USERFAULTFD: u32 = 374;
/// `__NR_io_uring_setup`.
pub const IO_URING_SETUP: u32 = 425;
/// `__NR_io_uring_enter`.
pub const IO_URING_ENTER: u32 = 426;
/// `__NR_io_uring_register`.
pub const IO_URING_REGISTER: u32 = 427;
/// `__NR_mount`.
pub const MOUNT: u32 = 21;
/// `__NR_umount2`.
pub const UMOUNT2: u32 = 52;
/// `__NR_pivot_root`.
pub const PIVOT_ROOT: u32 = 217;
/// `__NR_chroot`.
pub const CHROOT: u32 = 61;
/// `__NR_open_tree`.
pub const OPEN_TREE: u32 = 428;
/// `__NR_move_mount`.
pub const MOVE_MOUNT: u32 = 429;
/// `__NR_fsopen`.
pub const FSOPEN: u32 = 430;
/// `__NR_fsconfig`.
pub const FSCONFIG: u32 = 431;
/// `__NR_fsmount`.
pub const FSMOUNT: u32 = 432;
/// `__NR_fspick`.
pub const FSPICK: u32 = 433;
/// `__NR_mount_setattr`.
pub const MOUNT_SETATTR: u32 = 442;
/// `__NR_unshare`.
pub const UNSHARE: u32 = 310;
/// `__NR_setns`.
pub const SETNS: u32 = 346;
/// `__NR_init_module`.
pub const INIT_MODULE: u32 = 128;
/// `__NR_finit_module`.
pub const FINIT_MODULE: u32 = 350;
/// `__NR_delete_module`.
pub const DELETE_MODULE: u32 = 129;
/// `__NR_keyctl`.
pub const KEYCTL: u32 = 288;
/// `__NR_add_key`.
pub const ADD_KEY: u32 = 286;
/// `__NR_request_key`.
pub const REQUEST_KEY: u32 = 287;
/// `__NR_reboot`.
pub const REBOOT: u32 = 88;
/// `__NR_swapon`.
pub const SWAPON: u32 = 87;
/// `__NR_swapoff`.
pub const SWAPOFF: u32 = 115;
/// `__NR_acct`.
pub const ACCT: u32 = 51;
/// `__NR_quotactl`.
pub const QUOTACTL: u32 = 131;
/// `__NR_quotactl_fd`.
pub const QUOTACTL_FD: u32 = 443;
/// `__NR_syslog`.
pub const SYSLOG: u32 = 103;
/// `__NR_open_by_handle_at`.
pub const OPEN_BY_HANDLE_AT: u32 = 342;
/// `__NR_name_to_handle_at`.
pub const NAME_TO_HANDLE_AT: u32 = 341;
/// `__NR_personality`.
pub const PERSONALITY: u32 = 136;
/// `__NR_umount`.
pub const UMOUNT: u32 = 22;
/// `__NR_iopl`.
pub const IOPL: u32 = 110;
/// `__NR_ioperm`.
pub const IOPERM: u32 = 101;
/// `__NR_modify_ldt`.
pub const MODIFY_LDT: u32 = 123;
/// `__NR_vm86`.
pub const VM86: u32 = 166;
/// `__NR_vm86old`.
pub const VM86OLD: u32 = 113;
/// `__NR_socketcall` (socket multiplexer).
pub const SOCKETCALL: u32 = 102;
/// `__NR_socket`.
pub const SOCKET: u32 = 359;
/// `__NR_socketpair`.
pub const SOCKETPAIR: u32 = 360;
/// `__NR_connect`.
pub const CONNECT: u32 = 362;
/// `__NR_bind`.
pub const BIND: u32 = 361;
/// `__NR_listen`.
pub const LISTEN: u32 = 363;
/// `__NR_accept4`.
pub const ACCEPT4: u32 = 364;
/// `__NR_sendto`.
pub const SENDTO: u32 = 369;
/// `__NR_sendmsg`.
pub const SENDMSG: u32 = 370;
/// `__NR_sendmmsg`.
pub const SENDMMSG: u32 = 345;
/// `__NR_recvfrom`.
pub const RECVFROM: u32 = 371;
/// `__NR_recvmsg`.
pub const RECVMSG: u32 = 372;
/// `__NR_recvmmsg`.
pub const RECVMMSG: u32 = 337;
/// `__NR_setsockopt`.
pub const SETSOCKOPT: u32 = 366;
/// `__NR_getsockopt`.
pub const GETSOCKOPT: u32 = 365;
/// `__NR_shutdown`.
pub const SHUTDOWN: u32 = 373;
/// `__NR_recvmmsg_time64` (not exposed by `libc`).
pub const RECVMMSG_TIME64: u32 = 417;
/// `__NR_execve`.
pub const EXECVE: u32 = 11;
/// `__NR_execveat`.
pub const EXECVEAT: u32 = 358;
/// `__NR_clone`.
pub const CLONE: u32 = 120;
/// `__NR_clone3`.
pub const CLONE3: u32 = 435;
/// `__NR_mmap2`.
pub const MMAP2: u32 = 192;
/// `__NR_mprotect`.
pub const MPROTECT: u32 = 125;
/// `__NR_pkey_mprotect`.
pub const PKEY_MPROTECT: u32 = 380;
/// `__NR_shmat` (direct syscall since Linux 5.1; not exposed by `libc`).
pub const SHMAT: u32 = 397;
/// `__NR_memfd_create`.
pub const MEMFD_CREATE: u32 = 356;
/// `__NR_mmap` (struct-pointer `old_mmap`; `libc::SYS_mmap`).
pub const OLD_MMAP: u32 = 90;
/// `__NR_ipc` (SysV IPC multiplexer).
pub const IPC: u32 = 117;

/// Privileged or high-risk syscalls always denied.
const DENIED_BASE: &[u32] = &[
    PTRACE,
    PROCESS_VM_READV,
    PROCESS_VM_WRITEV,
    PROCESS_MADVISE,
    PIDFD_GETFD,
    KCMP,
    KEXEC_LOAD,
    BPF,
    PERF_EVENT_OPEN,
    USERFAULTFD,
    IO_URING_SETUP,
    IO_URING_ENTER,
    IO_URING_REGISTER,
    MOUNT,
    UMOUNT2,
    PIVOT_ROOT,
    CHROOT,
    OPEN_TREE,
    MOVE_MOUNT,
    FSOPEN,
    FSCONFIG,
    FSMOUNT,
    FSPICK,
    MOUNT_SETATTR,
    UNSHARE,
    SETNS,
    INIT_MODULE,
    FINIT_MODULE,
    DELETE_MODULE,
    KEYCTL,
    ADD_KEY,
    REQUEST_KEY,
    REBOOT,
    SWAPON,
    SWAPOFF,
    ACCT,
    QUOTACTL,
    QUOTACTL_FD,
    SYSLOG,
    OPEN_BY_HANDLE_AT,
    NAME_TO_HANDLE_AT,
    PERSONALITY,
    UMOUNT,
    IOPL,
    IOPERM,
    MODIFY_LDT,
    VM86,
    VM86OLD,
];
/// Networking syscalls denied when `no_net` is set.
const DENIED_NET: &[u32] = &[
    SOCKETCALL,
    SOCKET,
    SOCKETPAIR,
    CONNECT,
    BIND,
    LISTEN,
    ACCEPT4,
    SENDTO,
    SENDMSG,
    SENDMMSG,
    RECVFROM,
    RECVMSG,
    RECVMMSG,
    SETSOCKOPT,
    GETSOCKOPT,
    SHUTDOWN,
    RECVMMSG_TIME64,
];
/// Program-execution syscalls denied when `no_exec` is set.
const DENIED_EXEC: &[u32] = &[EXECVE, EXECVEAT];
/// Syscalls with uninspectable memory-protection arguments, denied under `no_rwx`.
pub const LEGACY_RWX_DENIED: &[u32] = &[OLD_MMAP];

/// Built-in Linux 32-bit x86 (`i386`) [`SyscallTable`].
pub const TABLE: SyscallTable = SyscallTable {
    denied_base: DENIED_BASE,
    denied_net: DENIED_NET,
    denied_exec: DENIED_EXEC,
    clone: CLONE,
    clone3: CLONE3,
    mmap: MMAP2,
    mprotect: MPROTECT,
    pkey_mprotect: PKEY_MPROTECT,
    shmat: SHMAT,
    memfd_create: MEMFD_CREATE,
};

#[cfg(all(target_os = "linux", target_arch = "x86"))]
mod libc_assertions {
    use super::*;

    assert_libc_nr!(PTRACE, SYS_ptrace);
    assert_libc_nr!(PROCESS_VM_READV, SYS_process_vm_readv);
    assert_libc_nr!(PROCESS_VM_WRITEV, SYS_process_vm_writev);
    assert_libc_nr!(PROCESS_MADVISE, SYS_process_madvise);
    assert_libc_nr!(PIDFD_GETFD, SYS_pidfd_getfd);
    assert_libc_nr!(KCMP, SYS_kcmp);
    assert_libc_nr!(KEXEC_LOAD, SYS_kexec_load);
    assert_libc_nr!(BPF, SYS_bpf);
    assert_libc_nr!(PERF_EVENT_OPEN, SYS_perf_event_open);
    assert_libc_nr!(USERFAULTFD, SYS_userfaultfd);
    assert_libc_nr!(IO_URING_SETUP, SYS_io_uring_setup);
    assert_libc_nr!(IO_URING_ENTER, SYS_io_uring_enter);
    assert_libc_nr!(IO_URING_REGISTER, SYS_io_uring_register);
    assert_libc_nr!(MOUNT, SYS_mount);
    assert_libc_nr!(UMOUNT2, SYS_umount2);
    assert_libc_nr!(PIVOT_ROOT, SYS_pivot_root);
    assert_libc_nr!(CHROOT, SYS_chroot);
    assert_libc_nr!(OPEN_TREE, SYS_open_tree);
    assert_libc_nr!(MOVE_MOUNT, SYS_move_mount);
    assert_libc_nr!(FSOPEN, SYS_fsopen);
    assert_libc_nr!(FSCONFIG, SYS_fsconfig);
    assert_libc_nr!(FSMOUNT, SYS_fsmount);
    assert_libc_nr!(FSPICK, SYS_fspick);
    assert_libc_nr!(MOUNT_SETATTR, SYS_mount_setattr);
    assert_libc_nr!(UNSHARE, SYS_unshare);
    assert_libc_nr!(SETNS, SYS_setns);
    assert_libc_nr!(INIT_MODULE, SYS_init_module);
    assert_libc_nr!(FINIT_MODULE, SYS_finit_module);
    assert_libc_nr!(DELETE_MODULE, SYS_delete_module);
    assert_libc_nr!(KEYCTL, SYS_keyctl);
    assert_libc_nr!(ADD_KEY, SYS_add_key);
    assert_libc_nr!(REQUEST_KEY, SYS_request_key);
    assert_libc_nr!(REBOOT, SYS_reboot);
    assert_libc_nr!(SWAPON, SYS_swapon);
    assert_libc_nr!(SWAPOFF, SYS_swapoff);
    assert_libc_nr!(ACCT, SYS_acct);
    assert_libc_nr!(QUOTACTL, SYS_quotactl);
    assert_libc_nr!(QUOTACTL_FD, SYS_quotactl_fd);
    assert_libc_nr!(SYSLOG, SYS_syslog);
    assert_libc_nr!(OPEN_BY_HANDLE_AT, SYS_open_by_handle_at);
    assert_libc_nr!(NAME_TO_HANDLE_AT, SYS_name_to_handle_at);
    assert_libc_nr!(PERSONALITY, SYS_personality);
    assert_libc_nr!(UMOUNT, SYS_umount);
    assert_libc_nr!(IOPL, SYS_iopl);
    assert_libc_nr!(IOPERM, SYS_ioperm);
    assert_libc_nr!(MODIFY_LDT, SYS_modify_ldt);
    assert_libc_nr!(VM86, SYS_vm86);
    assert_libc_nr!(VM86OLD, SYS_vm86old);
    assert_libc_nr!(SOCKETCALL, SYS_socketcall);
    assert_libc_nr!(SOCKET, SYS_socket);
    assert_libc_nr!(SOCKETPAIR, SYS_socketpair);
    assert_libc_nr!(CONNECT, SYS_connect);
    assert_libc_nr!(BIND, SYS_bind);
    assert_libc_nr!(LISTEN, SYS_listen);
    assert_libc_nr!(ACCEPT4, SYS_accept4);
    assert_libc_nr!(SENDTO, SYS_sendto);
    assert_libc_nr!(SENDMSG, SYS_sendmsg);
    assert_libc_nr!(SENDMMSG, SYS_sendmmsg);
    assert_libc_nr!(RECVFROM, SYS_recvfrom);
    assert_libc_nr!(RECVMSG, SYS_recvmsg);
    assert_libc_nr!(RECVMMSG, SYS_recvmmsg);
    assert_libc_nr!(SETSOCKOPT, SYS_setsockopt);
    assert_libc_nr!(GETSOCKOPT, SYS_getsockopt);
    assert_libc_nr!(SHUTDOWN, SYS_shutdown);
    assert_libc_nr!(EXECVE, SYS_execve);
    assert_libc_nr!(EXECVEAT, SYS_execveat);
    assert_libc_nr!(CLONE, SYS_clone);
    assert_libc_nr!(CLONE3, SYS_clone3);
    assert_libc_nr!(MMAP2, SYS_mmap2);
    assert_libc_nr!(MPROTECT, SYS_mprotect);
    assert_libc_nr!(PKEY_MPROTECT, SYS_pkey_mprotect);
    assert_libc_nr!(MEMFD_CREATE, SYS_memfd_create);
    assert_libc_nr!(OLD_MMAP, SYS_mmap);
    assert_libc_nr!(IPC, SYS_ipc);
}

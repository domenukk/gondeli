// SPDX-License-Identifier: MIT OR Apache-2.0
//! Unit tests for the seccomp-BPF filter builder and the per-architecture syscall tables.

use super::*;

const PROT_NONE_BIT: u32 = 0;
const PROT_READ_BIT: u32 = 1;
const PROT_GROWSDOWN_BIT: u32 = 0x0100_0000;
/// Arbitrary benign syscall numbers (`read`/`write`/`getpid`-class) never present in any denylist.
const BENIGN_NRS: [u32; 3] = [0, 1, 3];
/// Every architecture supported by the filter builder.
const ALL_ARCHES: [TargetArch; 5] = [
    TargetArch::X86_64,
    TargetArch::Aarch64,
    TargetArch::Riscv64,
    TargetArch::Arm,
    TargetArch::X86,
];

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
    any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64",
        target_arch = "arm",
        target_arch = "x86"
    )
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
    assert_eq!(
        host_syscall_table(),
        host_target_arch().unwrap().syscall_table()
    );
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
        libc::SYS_process_madvise,
        libc::SYS_kcmp,
        libc::SYS_syslog,
        libc::SYS_open_by_handle_at,
        libc::SYS_personality,
    ] {
        let d = SeccompData {
            nr: (nr as u32).cast_signed(),
            arch,
            ..SeccompData::default()
        };
        assert_eq!(eval_bpf(&prog, &d), ret_errno(ERRNO_EPERM), "nr={nr}");
    }
}

fn data_for(arch: TargetArch, nr: u32, args: [u64; SECCOMP_ARG_COUNT]) -> SeccompData {
    SeccompData {
        nr: nr as i32,
        arch: arch.audit_arch(),
        instruction_pointer: 0,
        args,
    }
}

#[test]
fn every_arch_table_denies_base_net_exec_and_kills_foreign_abis() {
    let cfg = SeccompConfig {
        no_net: true,
        no_rwx: true,
        no_exec: true,
        no_new_exec: false,
        deny_errno: ERRNO_EPERM,
    };
    for arch in ALL_ARCHES {
        let table = arch.syscall_table();
        let prog = build_filter(arch, &table, &cfg).unwrap();
        assert!(prog.len() < BPF_MAX_INSNS, "{arch:?}");
        let no_args = [0u64; SECCOMP_ARG_COUNT];
        for &nr in table
            .denied_base
            .iter()
            .chain(table.denied_net)
            .chain(table.denied_exec)
            .chain(arch.legacy_rwx_denied())
        {
            assert_eq!(
                eval_bpf(&prog, &data_for(arch, nr, no_args)),
                ret_errno(ERRNO_EPERM),
                "{arch:?} nr={nr}"
            );
        }
        for nr in BENIGN_NRS {
            assert_eq!(
                eval_bpf(&prog, &data_for(arch, nr, no_args)),
                SECCOMP_RET_ALLOW,
                "{arch:?} benign nr={nr}"
            );
        }
        for other in ALL_ARCHES {
            if other == arch {
                continue;
            }
            let foreign = SeccompData {
                nr: 0,
                arch: other.audit_arch(),
                ..SeccompData::default()
            };
            assert_eq!(eval_bpf(&prog, &foreign), SECCOMP_RET_KILL_PROCESS);
        }
        let c3 = data_for(arch, table.clone3, no_args);
        assert_eq!(eval_bpf(&prog, &c3), ret_errno(ERRNO_ENOSYS), "{arch:?}");
    }
}

#[test]
fn arch_tables_have_unique_numbers_and_known_anchors() {
    for arch in ALL_ARCHES {
        let table = arch.syscall_table();
        let mut all: Vec<u32> = table
            .denied_base
            .iter()
            .chain(table.denied_net)
            .chain(table.denied_exec)
            .chain(arch.legacy_rwx_denied())
            .copied()
            .chain([
                table.clone,
                table.clone3,
                table.mmap,
                table.mprotect,
                table.pkey_mprotect,
                table.shmat,
                table.memfd_create,
            ])
            .collect();
        let total = all.len();
        all.sort_unstable();
        all.dedup();
        assert_eq!(all.len(), total, "{arch:?} has duplicate syscall numbers");
    }
    assert_eq!(TargetArch::Riscv64.syscall_table(), sys_generic::TABLE);
    assert_eq!(TargetArch::Aarch64.syscall_table(), sys_generic::TABLE);
    assert_eq!(sys_x86::TABLE.mmap, sys_x86::MMAP2);
    assert_eq!(sys_arm::TABLE.mmap, sys_arm::MMAP2);
    assert!(sys_x86::TABLE.denied_net.contains(&sys_x86::SOCKETCALL));
    assert!(
        sys_arm::TABLE
            .denied_net
            .contains(&sys_arm::OABI_SOCKETCALL)
    );
    assert_eq!(AUDIT_ARCH_I386, 0x4000_0003);
    assert_eq!(AUDIT_ARCH_ARM, 0x4000_0028);
    assert_eq!(AUDIT_ARCH_RISCV64, 0xc000_00f3);
}

#[test]
fn i386_ipc_shmat_exec_is_denied_but_other_ipc_calls_pass() {
    const IPC_VERSION_SHIFT: u32 = 16;
    const IPC_CALL_SEMOP: u32 = 1;
    let arch = TargetArch::X86;
    let cfg = SeccompConfig {
        no_rwx: true,
        ..SeccompConfig::default()
    };
    let prog = build_filter(arch, &arch.syscall_table(), &cfg).unwrap();
    let ipc = |call: u32, flg: u32| {
        let mut args = [0u64; SECCOMP_ARG_COUNT];
        args[IPC_CALL_ARG_INDEX] = u64::from(call);
        args[IPC_SHMAT_FLG_ARG_INDEX] = u64::from(flg);
        eval_bpf(&prog, &data_for(arch, sys_x86::IPC, args))
    };
    assert_eq!(ipc(IPC_CALL_SHMAT, SHM_EXEC_BIT), ret_errno(ERRNO_EPERM));
    assert_eq!(
        ipc(IPC_CALL_SHMAT | (1 << IPC_VERSION_SHIFT), SHM_EXEC_BIT),
        ret_errno(ERRNO_EPERM)
    );
    assert_eq!(ipc(IPC_CALL_SHMAT, SHM_RDONLY_BIT), SECCOMP_RET_ALLOW);
    assert_eq!(ipc(IPC_CALL_SEMOP, SHM_EXEC_BIT), SECCOMP_RET_ALLOW);
    // Without `no_rwx`/`no_new_exec` the ipc check and `old_mmap` denial are absent.
    let plain = build_filter(arch, &arch.syscall_table(), &SeccompConfig::default()).unwrap();
    let mut args = [0u64; SECCOMP_ARG_COUNT];
    args[IPC_CALL_ARG_INDEX] = u64::from(IPC_CALL_SHMAT);
    args[IPC_SHMAT_FLG_ARG_INDEX] = u64::from(SHM_EXEC_BIT);
    assert_eq!(
        eval_bpf(&plain, &data_for(arch, sys_x86::IPC, args)),
        SECCOMP_RET_ALLOW
    );
    assert_eq!(
        eval_bpf(
            &plain,
            &data_for(arch, sys_x86::OLD_MMAP, [0; SECCOMP_ARG_COUNT])
        ),
        SECCOMP_RET_ALLOW
    );
    // `mmap2` with `PROT_WRITE | PROT_EXEC` is denied; `PROT_READ | PROT_EXEC` passes.
    let mut wx = [0u64; SECCOMP_ARG_COUNT];
    wx[PROT_ARG_INDEX] = u64::from(PROT_WX_MASK);
    assert_eq!(
        eval_bpf(&prog, &data_for(arch, sys_x86::MMAP2, wx)),
        ret_errno(ERRNO_EPERM)
    );
    let mut rx = [0u64; SECCOMP_ARG_COUNT];
    rx[PROT_ARG_INDEX] = u64::from(PROT_READ_BIT | PROT_EXEC_BIT);
    assert_eq!(
        eval_bpf(&prog, &data_for(arch, sys_x86::MMAP2, rx)),
        SECCOMP_RET_ALLOW
    );
}

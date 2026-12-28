// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-13 regression tests for `gndli-sandbox-launch` `no_new_exec`, `SYS_memfd_create`, and
//! inherited file-descriptor scrubbing (`>= 3`) in `exec_sandboxed`.

#![forbid(unsafe_code)]

use gndli_sandbox_launch::seccomp::{
    AUDIT_ARCH_AARCH64, AUDIT_ARCH_X86_64, BPF_ABS, BPF_ALU, BPF_AND, BPF_JEQ, BPF_JGE, BPF_JMP,
    BPF_K, BPF_LD, BPF_RET, BPF_W, ERRNO_EPERM, PROT_EXEC_BIT, PROT_WRITE_BIT, SECCOMP_RET_ALLOW,
    SHM_EXEC_BIT, build_filter, offset_arch, offset_arg_low, offset_nr, ret_errno,
};
use gndli_sandbox_launch::{SeccompConfig, SeccompData, SockFilter, SyscallTable, TargetArch};

const PROT_NONE_BIT: u32 = 0;
const PROT_READ_BIT: u32 = 1;
const PROT_ARG_INDEX: usize = 2;
const SHMAT_FLG_ARG_INDEX: usize = 2;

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
            acc = read_word(data, insn.k);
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
    panic!("BPF program terminated without RET");
}

fn read_word(data: &SeccompData, offset: u32) -> u32 {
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

#[test]
fn no_new_exec_blocks_all_prot_exec_and_memfd_create_on_both_arches() {
    let table = sample_table();
    let cfg = SeccompConfig {
        no_net: false,
        no_rwx: false,
        no_exec: false,
        no_new_exec: true,
        deny_errno: ERRNO_EPERM,
    };

    for (target, audit_arch) in [
        (TargetArch::X86_64, AUDIT_ARCH_X86_64),
        (TargetArch::Aarch64, AUDIT_ARCH_AARCH64),
    ] {
        let prog = build_filter(target, &table, &cfg).expect("build filter");

        // `memfd_create` is denied.
        let memfd = SeccompData {
            nr: table.memfd_create as i32,
            arch: audit_arch,
            ..SeccompData::default()
        };
        assert_eq!(eval_bpf(&prog, &memfd), ret_errno(ERRNO_EPERM));

        // `shmat` with `SHM_EXEC` is denied.
        let mut shm_args = [0u64; 6];
        shm_args[SHMAT_FLG_ARG_INDEX] = u64::from(SHM_EXEC_BIT);
        assert_eq!(
            eval_bpf(
                &prog,
                &SeccompData {
                    nr: table.shmat as i32,
                    arch: audit_arch,
                    instruction_pointer: 0,
                    args: shm_args,
                }
            ),
            ret_errno(ERRNO_EPERM)
        );

        // Non-exec protections remain allowed; ANY `PROT_EXEC` (including `RW -> RX`) is denied.
        let allowed = [
            PROT_NONE_BIT,
            PROT_READ_BIT,
            PROT_WRITE_BIT,
            PROT_READ_BIT | PROT_WRITE_BIT,
        ];
        let denied = [
            PROT_EXEC_BIT,
            PROT_READ_BIT | PROT_EXEC_BIT,
            PROT_WRITE_BIT | PROT_EXEC_BIT,
            PROT_READ_BIT | PROT_WRITE_BIT | PROT_EXEC_BIT,
        ];
        for nr in [table.mmap, table.mprotect, table.pkey_mprotect] {
            for prot in allowed {
                let mut args = [0u64; 6];
                args[PROT_ARG_INDEX] = u64::from(prot);
                assert_eq!(
                    eval_bpf(
                        &prog,
                        &SeccompData {
                            nr: nr as i32,
                            arch: audit_arch,
                            instruction_pointer: 0,
                            args,
                        }
                    ),
                    SECCOMP_RET_ALLOW,
                    "target={target:?} nr={nr} prot={prot:#x}"
                );
            }
            for prot in denied {
                let mut args = [0u64; 6];
                args[PROT_ARG_INDEX] = u64::from(prot);
                assert_eq!(
                    eval_bpf(
                        &prog,
                        &SeccompData {
                            nr: nr as i32,
                            arch: audit_arch,
                            instruction_pointer: 0,
                            args,
                        }
                    ),
                    ret_errno(ERRNO_EPERM),
                    "target={target:?} nr={nr} prot={prot:#x}"
                );
            }
        }
    }
}

#[test]
fn no_rwx_without_no_new_exec_denies_memfd_create_while_allowing_rx() {
    let table = sample_table();
    let cfg = SeccompConfig {
        no_net: false,
        no_rwx: true,
        no_exec: false,
        no_new_exec: false,
        deny_errno: ERRNO_EPERM,
    };
    let prog = build_filter(TargetArch::X86_64, &table, &cfg).expect("build filter");

    let memfd = SeccompData {
        nr: table.memfd_create as i32,
        arch: AUDIT_ARCH_X86_64,
        ..SeccompData::default()
    };
    assert_eq!(eval_bpf(&prog, &memfd), ret_errno(ERRNO_EPERM));

    let mut rx_args = [0u64; 6];
    rx_args[PROT_ARG_INDEX] = u64::from(PROT_READ_BIT | PROT_EXEC_BIT);
    assert_eq!(
        eval_bpf(
            &prog,
            &SeccompData {
                nr: table.mmap as i32,
                arch: AUDIT_ARCH_X86_64,
                instruction_pointer: 0,
                args: rx_args,
            }
        ),
        SECCOMP_RET_ALLOW
    );

    let mut rwx_args = [0u64; 6];
    rwx_args[PROT_ARG_INDEX] = u64::from(PROT_READ_BIT | PROT_WRITE_BIT | PROT_EXEC_BIT);
    assert_eq!(
        eval_bpf(
            &prog,
            &SeccompData {
                nr: table.mprotect as i32,
                arch: AUDIT_ARCH_X86_64,
                instruction_pointer: 0,
                args: rwx_args,
            }
        ),
        ret_errno(ERRNO_EPERM)
    );
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod linux_live {
    use std::collections::BTreeSet;
    use std::fs;
    use std::net::TcpListener;
    use std::path::PathBuf;
    use std::process::Command;

    use gndli_sandbox_launch::seccomp::ERRNO_EPERM;
    use gndli_sandbox_launch::{SeccompConfig, apply_seccomp_only, probe};

    const CHILD_ENV: &str = "GNDLI_W13_SECCOMP_CHILD";
    const CHILD_TEST: &str = "linux_live::child_dispatch";

    fn launcher_bin() -> PathBuf {
        PathBuf::from(env!("CARGO_BIN_EXE_gndli-sandbox-launch"))
    }

    fn sys_ro_paths() -> BTreeSet<PathBuf> {
        let mut dirs = BTreeSet::new();
        for cand in [
            "/usr/lib",
            "/usr/lib64",
            "/lib",
            "/lib64",
            "/etc/ld.so.cache",
            "/bin",
            "/usr/bin",
            "/dev/null",
        ] {
            if let Ok(canon) = fs::canonicalize(cand) {
                let _ins = dirs.insert(canon);
            }
        }
        dirs
    }

    #[test]
    fn child_dispatch() {
        let Ok(mode) = std::env::var(CHILD_ENV) else {
            return;
        };
        if mode == "post_exec_no_new_exec" {
            let cfg = SeccompConfig {
                no_net: true,
                no_rwx: true,
                no_exec: true,
                no_new_exec: true,
                deny_errno: ERRNO_EPERM,
            };
            let applied = apply_seccomp_only(&cfg, true).expect("apply_seccomp_only");
            assert!(applied.no_new_privs);
            assert!(applied.seccomp_insns > 0);

            let status = fs::read_to_string("/proc/self/status").expect("status");
            assert!(status.contains("Seccomp:\t2"), "status={status}");

            // Large RW allocation (triggers anonymous `mmap(PROT_READ | PROT_WRITE)`) succeeds.
            let mut buf = vec![0x5au8; 4 * 1024 * 1024];
            let last = buf.len() - 1;
            buf[0] = 1;
            buf[last] = 2;
            assert_eq!(buf[0] + buf[last], 3);

            // Network and exec remain blocked with EPERM.
            let net_err = TcpListener::bind("127.0.0.1:0").expect_err("net blocked");
            assert_eq!(net_err.raw_os_error(), Some(i32::from(ERRNO_EPERM)));
            let exec_err = Command::new("/usr/bin/true")
                .status()
                .expect_err("exec blocked");
            assert_eq!(exec_err.raw_os_error(), Some(i32::from(ERRNO_EPERM)));
        }
    }

    #[test]
    fn live_post_exec_no_new_exec_filter_installs_and_permits_rw_mmap() {
        if !probe().seccomp_filter_supported {
            return;
        }
        let exe = std::env::current_exe().expect("current_exe");
        let out = Command::new(exe)
            .env(CHILD_ENV, "post_exec_no_new_exec")
            .args(["--exact", CHILD_TEST, "--nocapture"])
            .output()
            .expect("spawn child");
        assert!(
            out.status.success(),
            "child failed: stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn live_exec_sandboxed_closes_inherited_fds_ge_3() {
        let rep = probe();
        if !rep.ready {
            return;
        }
        let Ok(sh_path) = fs::canonicalize("/bin/sh") else {
            return;
        };
        let launcher = fs::canonicalize(launcher_bin()).expect("launcher");
        let mut ro_args = String::new();
        for p in sys_ro_paths() {
            ro_args.push_str(" --ro ");
            ro_args.push_str(&p.to_string_lossy());
        }
        // Open fd 7 non-O_CLOEXEC in `/bin/sh`, exec `gndli-sandbox-launch`, and verify fd 7 is
        // closed (EBADF) inside the sandboxed child while stdout (fd 1) works normally.
        let script = format!(
            "exec 7</dev/null; exec \"{}\" --no-net --no-rwx{ro_args} -- \"{}\" -c 'if (exec 0<&7) 2>/dev/null; then echo LEAKED; exit 9; else echo CLOSED; fi'",
            launcher.display(),
            sh_path.display()
        );
        let out = Command::new(&sh_path)
            .args(["-c", &script])
            .output()
            .expect("run sh");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success(),
            "launcher failed: status={:?} stdout={stdout} stderr={stderr}",
            out.status
        );
        assert_eq!(stdout.trim(), "CLOSED", "fd 7 must be closed before execve");
    }
}

// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-14 regression tests for `gndli-sandbox-launch` multi-platform backends: Linux
//! `riscv64`/`arm`/`x86` seccomp tables, Landlock ABI v6 scopes with graceful downgrade,
//! `PR_SET_MDWE`, the macOS Seatbelt profile generator, the Windows sandbox plan, and the
//! OpenBSD `pledge`/`unveil` and FreeBSD Capsicum plans.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use gndli_sandbox_launch::bsd_policy::{check_capsicum_policy, pledge_promises, unveil_rules};
use gndli_sandbox_launch::landlock::{
    LANDLOCK_ABI_V3, LANDLOCK_ABI_V4, LANDLOCK_ABI_V5, LANDLOCK_ABI_V6,
    LANDLOCK_SCOPE_ABSTRACT_UNIX_SOCKET, LANDLOCK_SCOPE_SIGNAL, LandlockRulesetAttr,
    ruleset_attr_for_abi, ruleset_attr_size,
};
use gndli_sandbox_launch::seatbelt::{generate_sbpl, sbpl_path_literal};
use gndli_sandbox_launch::seccomp::{
    AUDIT_ARCH_ARM, AUDIT_ARCH_I386, AUDIT_ARCH_RISCV64, BPF_ABS, BPF_ALU, BPF_AND, BPF_JEQ,
    BPF_JGE, BPF_JMP, BPF_K, BPF_LD, BPF_RET, BPF_W, ERRNO_EPERM, PROT_EXEC_BIT, SECCOMP_RET_ALLOW,
    SECCOMP_RET_KILL_PROCESS, build_filter, offset_arch, offset_arg_low, offset_nr, ret_errno,
    sys_arm, sys_generic, sys_x86,
};
use gndli_sandbox_launch::windows_policy::{
    MITIGATION_PROHIBIT_DYNAMIC_CODE_ALWAYS_ON, RW_GRANT_RIGHTS, build_windows_plan,
};
use gndli_sandbox_launch::{
    LaunchSpec, SandboxPolicy, SeccompConfig, SeccompData, SockFilter, TargetArch,
};

/// Index of the `prot` argument for `mmap`/`mmap2`/`mprotect`.
const PROT_ARG_INDEX: usize = 2;
/// Number of syscall arguments in `seccomp_data`.
const ARG_COUNT: usize = 6;

fn eval_bpf(prog: &[SockFilter], data: &SeccompData) -> u32 {
    let ld_w_abs = BPF_LD | BPF_W | BPF_ABS;
    let jeq_k = BPF_JMP | BPF_JEQ | BPF_K;
    let jge_k = BPF_JMP | BPF_JGE | BPF_K;
    let and_k = BPF_ALU | BPF_AND | BPF_K;
    let ret_k = BPF_RET | BPF_K;
    let mut pc = 0usize;
    let mut acc = 0u32;
    while let Some(insn) = prog.get(pc) {
        pc += 1;
        if insn.code == ld_w_abs {
            acc = if insn.k == offset_nr() {
                data.nr.cast_unsigned()
            } else if insn.k == offset_arch() {
                data.arch
            } else {
                let idx = (0..ARG_COUNT)
                    .find(|&i| offset_arg_low(i) == insn.k)
                    .expect("known seccomp_data offset");
                data.args[idx] as u32
            };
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
    panic!("BPF program fell off the end");
}

fn call(arch: TargetArch, nr: u32, prot: u32) -> SeccompData {
    let mut args = [0u64; ARG_COUNT];
    args[PROT_ARG_INDEX] = u64::from(prot);
    SeccompData {
        nr: nr.cast_signed(),
        arch: arch.audit_arch(),
        instruction_pointer: 0,
        args,
    }
}

#[test]
fn new_arch_tables_enforce_net_and_legacy_multiplexers() {
    let cfg = SeccompConfig {
        no_net: true,
        no_rwx: true,
        ..SeccompConfig::default()
    };
    let deny = ret_errno(ERRNO_EPERM);

    let arm = build_filter(TargetArch::Arm, &TargetArch::Arm.syscall_table(), &cfg).unwrap();
    for nr in [
        sys_arm::SEND,
        sys_arm::RECV,
        sys_arm::RECVMMSG_TIME64,
        sys_arm::OABI_SOCKETCALL,
        sys_arm::OABI_OLD_MMAP,
        sys_arm::OABI_IPC,
        sys_arm::PTRACE,
    ] {
        assert_eq!(
            eval_bpf(&arm, &call(TargetArch::Arm, nr, 0)),
            deny,
            "arm {nr}"
        );
    }
    let wx = gndli_sandbox_launch::seccomp::PROT_WX_MASK;
    assert_eq!(
        eval_bpf(&arm, &call(TargetArch::Arm, sys_arm::MMAP2, wx)),
        deny
    );
    assert_eq!(
        eval_bpf(&arm, &call(TargetArch::Arm, sys_arm::MMAP2, PROT_EXEC_BIT)),
        SECCOMP_RET_ALLOW
    );

    let x86 = build_filter(TargetArch::X86, &TargetArch::X86.syscall_table(), &cfg).unwrap();
    for nr in [
        sys_x86::SOCKETCALL,
        sys_x86::SOCKET,
        sys_x86::OLD_MMAP,
        sys_x86::VM86,
        sys_x86::UMOUNT,
        sys_x86::IOPL,
    ] {
        assert_eq!(
            eval_bpf(&x86, &call(TargetArch::X86, nr, 0)),
            deny,
            "x86 {nr}"
        );
    }

    let rv = build_filter(
        TargetArch::Riscv64,
        &TargetArch::Riscv64.syscall_table(),
        &cfg,
    )
    .unwrap();
    assert_eq!(
        eval_bpf(&rv, &call(TargetArch::Riscv64, sys_generic::SOCKET, 0)),
        deny
    );
    // Same numbers under a foreign audit arch are killed (no cross-ABI confusion).
    for foreign in [AUDIT_ARCH_ARM, AUDIT_ARCH_I386] {
        let mut d = call(TargetArch::Riscv64, sys_generic::SOCKET, 0);
        d.arch = foreign;
        assert_eq!(eval_bpf(&rv, &d), SECCOMP_RET_KILL_PROCESS);
    }
    assert_eq!(TargetArch::Riscv64.audit_arch(), AUDIT_ARCH_RISCV64);
}

#[test]
fn landlock_v6_scopes_and_downgrade_sizes() {
    let v6 = ruleset_attr_for_abi(LANDLOCK_ABI_V6, true);
    assert_eq!(
        v6.scoped,
        LANDLOCK_SCOPE_ABSTRACT_UNIX_SOCKET | LANDLOCK_SCOPE_SIGNAL
    );
    assert_eq!(
        ruleset_attr_size(LANDLOCK_ABI_V6),
        size_of::<LandlockRulesetAttr>()
    );
    let v5 = ruleset_attr_for_abi(LANDLOCK_ABI_V5, true);
    assert_eq!(v5.scoped, 0);
    assert!(ruleset_attr_size(LANDLOCK_ABI_V5) < ruleset_attr_size(LANDLOCK_ABI_V6));
    assert_eq!(
        ruleset_attr_size(LANDLOCK_ABI_V4),
        ruleset_attr_size(LANDLOCK_ABI_V5)
    );
    let v3 = ruleset_attr_for_abi(LANDLOCK_ABI_V3, true);
    assert_eq!(v3.handled_access_net, 0);
    assert!(ruleset_attr_size(LANDLOCK_ABI_V3) < ruleset_attr_size(LANDLOCK_ABI_V4));
}

#[test]
fn seatbelt_profile_is_injection_safe() {
    let policy = SandboxPolicy {
        ro_paths: vec![PathBuf::from("/opt/a\"))(allow file-write* (subpath \"/")],
        rw_paths: vec![PathBuf::from("/private/tmp/w\\")],
        ..SandboxPolicy::default()
    };
    let profile = generate_sbpl(&policy, Path::new("/opt/a/bin")).unwrap();
    assert!(profile.starts_with("(version 1)\n(deny default)\n"));
    // Exactly one file-write rule (the escaped --rw path); the injected one stays inside a string.
    assert_eq!(profile.matches("(allow file-read* file-write*").count(), 1);
    assert!(profile.contains("(subpath \"/private/tmp/w\\\\\")"));
    assert!(sbpl_path_literal(Path::new("/x\u{7}")).is_err());
}

#[test]
fn windows_plan_and_bsd_plans_are_pure_and_fail_closed() {
    let spec = LaunchSpec {
        policy: SandboxPolicy {
            rw_paths: vec![PathBuf::from("C:\\out")],
            no_rwx: true,
            ..SandboxPolicy::default()
        },
        chdir: None,
        env: Vec::new(),
        program: PathBuf::from("C:\\bin\\tool.exe"),
        args: vec![OsString::from("x")],
    };
    let plan = build_windows_plan(&spec, &[]).unwrap();
    assert_ne!(
        plan.mitigation_policy & MITIGATION_PROHIBIT_DYNAMIC_CODE_ALWAYS_ON,
        0
    );
    assert!(plan.grants.iter().any(|g| g.access_mask == RW_GRANT_RIGHTS));

    let promises = pledge_promises(&spec.policy, true);
    assert!(promises.contains("wpath") && promises.contains("exec"));
    assert_eq!(unveil_rules(&spec.policy, None).len(), 1);
    assert!(check_capsicum_policy(&spec.policy).is_err());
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
mod linux_live {
    use std::process::Command;

    use gndli_sandbox_launch::landlock::{LANDLOCK_ABI_V6, scoped_for_abi};
    use gndli_sandbox_launch::{SandboxPolicy, SeccompConfig, apply_sandbox, apply_seccomp_only};

    const MODE_ENV: &str = "GNDLI_W14_SBX_MODE";
    const HELPER_TEST_NAME: &str = "linux_live::helper_dispatch";
    /// Linux `PR_GET_MDWE` `prctl` option.
    const PR_GET_MDWE: libc::c_int = 66;
    /// Linux `PR_MDWE_REFUSE_EXEC_GAIN` flag.
    const PR_MDWE_REFUSE_EXEC_GAIN: libc::c_int = 1;

    fn run_helper(mode: &str) -> String {
        let exe = std::env::current_exe().expect("current_exe");
        let out = Command::new(exe)
            .env(MODE_ENV, mode)
            .args([
                "--exact",
                HELPER_TEST_NAME,
                "--nocapture",
                "--test-threads=1",
            ])
            .output()
            .expect("spawn helper");
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        assert!(
            out.status.success(),
            "helper {mode} failed: {:?}\n{stdout}\n{}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
        stdout
    }

    #[test]
    fn helper_dispatch() {
        let Ok(mode) = std::env::var(MODE_ENV) else {
            return;
        };
        match mode.as_str() {
            "mdwe" => {
                let cfg = SeccompConfig {
                    no_new_exec: true,
                    ..SeccompConfig::default()
                };
                let applied = apply_seccomp_only(&cfg, true).expect("apply_seccomp_only");
                // SAFETY: `PR_GET_MDWE` takes no pointers; extra args must be zero.
                let flags = unsafe { libc::prctl(PR_GET_MDWE, 0, 0, 0, 0) };
                if applied.mdwe_refuse_exec_gain {
                    assert_eq!(flags & PR_MDWE_REFUSE_EXEC_GAIN, PR_MDWE_REFUSE_EXEC_GAIN);
                }
                println!("W14_OK:mdwe:{}", applied.mdwe_refuse_exec_gain);
            }
            "scope" => {
                let policy = SandboxPolicy {
                    require_landlock: false,
                    ..SandboxPolicy::default()
                };
                let applied = apply_sandbox(&policy).expect("apply_sandbox");
                let abi = applied.landlock_abi.unwrap_or(0);
                assert_eq!(applied.landlock_scoped, scoped_for_abi(abi));
                // SAFETY: `getppid` has no arguments; `kill(pid, 0)` only checks permission.
                let rc = unsafe { libc::kill(libc::getppid(), 0) };
                let errno = std::io::Error::last_os_error().raw_os_error();
                if abi >= LANDLOCK_ABI_V6 {
                    assert_eq!(rc, -1);
                    assert_eq!(errno, Some(libc::EPERM));
                }
                println!("W14_OK:scope:{abi}");
            }
            other => panic!("unknown helper mode {other}"),
        }
    }

    #[test]
    fn mdwe_is_enabled_or_gracefully_skipped() {
        if !gndli_sandbox_launch::probe().seccomp_filter_supported {
            return;
        }
        assert!(run_helper("mdwe").contains("W14_OK:mdwe:"));
    }

    #[test]
    fn landlock_v6_signal_scope_blocks_parent_signals() {
        if gndli_sandbox_launch::probe().landlock_abi.is_none() {
            return;
        }
        assert!(run_helper("scope").contains("W14_OK:scope:"));
    }
}

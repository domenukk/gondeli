// SPDX-License-Identifier: MIT OR Apache-2.0
//! Regression tests for `--binary` `LinuxUserEnv` attachment and per-iteration reset.

#![forbid(unsafe_code)]

use std::fs;
use std::path::Path;
use std::sync::Arc;

use gndli_core::Address;
use gndli_emu::{Emulator, EmulatorConfig, PagePerm, SyscallKind};
use gndli_fuzz::{FuzzError, FuzzStrategyConfig, IterationReset, run_fuzzer_with_reset};
use gndli_system::fuzz::InputTarget;

use crate::cli::CliArgs;
use crate::loader::load_target_into_emulator;
use crate::main_tests::{MiniX86Decoder, RAM, unique_test_dir, x86_mini_info};

const ELF_HEADER_LEN: usize = 64 + 56;
const ELF_BASE_VA: u64 = 0x40_0000;
const ELF_ENTRY_VA: u64 = ELF_BASE_VA + ELF_HEADER_LEN as u64;
const INPUT_VA: u64 = 0x2000_0000;
const WARMUP_BRK: u32 = 0x1001_1000;
const ITER_BRK: u32 = 0x1001_2000;
const CRASH_VA: u32 = 0xdead_0000;
const SYS_WRITE: u32 = 1;
const SYS_BRK: u32 = 12;
const SYS_EXIT_GROUP: u32 = 231;
const SYS_EPOLL_CREATE1: u32 = 291;
const FIRST_DYNAMIC_FD: u64 = 3;
const OP_MOV_EAX: u8 = 0xb8;
const OP_MOV_EDI: u8 = 0xbf;
const OP_MOV_ESI: u8 = 0xbe;
const OP_MOV_EDX: u8 = 0xba;
const OP_SYSCALL: [u8; 2] = [0x0f, 0x05];

struct SyscallResult {
    exit: Option<i32>,
    ret: u64,
}

struct BuiltProgram {
    code: Vec<u8>,
    fuzz_pc: u64,
}

struct ResetCase<'a> {
    name: &'a str,
    crash_on_g: bool,
    seeds: Vec<Vec<u8>>,
    enable_tmin: bool,
}

fn write_mini_elf(path: &Path, code: &[u8]) {
    let mut elf = vec![0u8; ELF_HEADER_LEN + code.len().max(4)];
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 2;
    elf[5] = 1;
    elf[6] = 1;
    elf[16..18].copy_from_slice(&2u16.to_le_bytes());
    elf[18..20].copy_from_slice(&62u16.to_le_bytes());
    elf[20..24].copy_from_slice(&1u32.to_le_bytes());
    elf[24..32].copy_from_slice(&ELF_ENTRY_VA.to_le_bytes());
    elf[32..40].copy_from_slice(&64u64.to_le_bytes());
    elf[52..54].copy_from_slice(&64u16.to_le_bytes());
    elf[54..56].copy_from_slice(&56u16.to_le_bytes());
    elf[56..58].copy_from_slice(&1u16.to_le_bytes());
    let ph = 64;
    elf[ph..ph + 4].copy_from_slice(&1u32.to_le_bytes());
    elf[ph + 4..ph + 8].copy_from_slice(&5u32.to_le_bytes());
    elf[ph + 16..ph + 24].copy_from_slice(&ELF_BASE_VA.to_le_bytes());
    elf[ph + 24..ph + 32].copy_from_slice(&ELF_BASE_VA.to_le_bytes());
    let file_len = elf.len() as u64;
    elf[ph + 32..ph + 40].copy_from_slice(&file_len.to_le_bytes());
    elf[ph + 40..ph + 48].copy_from_slice(&file_len.to_le_bytes());
    elf[ph + 48..ph + 56].copy_from_slice(&0x1000u64.to_le_bytes());
    elf[ELF_HEADER_LEN..ELF_HEADER_LEN + code.len()].copy_from_slice(code);
    fs::write(path, &elf).expect("write elf");
}

fn push_mov_imm32(code: &mut Vec<u8>, opcode: u8, imm: u32) {
    code.push(opcode);
    code.extend_from_slice(&imm.to_le_bytes());
}

fn invoke_x64_syscall(emu: &mut Emulator, nr: u64, arg0: u64) -> SyscallResult {
    let mut handler = emu
        .take_syscall_handler()
        .expect("expected attached LinuxUserEnv syscall handler");
    let info = emu.isa_info().clone();
    let mut cpu = emu.cpu().clone();
    let pc = cpu.pc;
    cpu.set_reg(&info, "RAX", u128::from(nr)).expect("set RAX");
    cpu.set_reg(&info, "RDI", u128::from(arg0))
        .expect("set RDI");
    let exit = handler
        .handle_syscall(
            &mut cpu,
            emu.mmu_mut(),
            &info,
            pc,
            SyscallKind::Syscall,
            None,
        )
        .expect("syscall");
    let ret = cpu.get_reg(&info, "RAX").expect("get RAX") as u64;
    emu.set_syscall_handler(Some(handler));
    SyscallResult { exit, ret }
}

fn build_syscall_program(crash_on_g: bool) -> BuiltProgram {
    let mut code = Vec::new();
    // Warmup before `--run-until`: grow brk to WARMUP_BRK (must survive resets).
    push_mov_imm32(&mut code, OP_MOV_EAX, SYS_BRK);
    push_mov_imm32(&mut code, OP_MOV_EDI, WARMUP_BRK);
    code.extend_from_slice(&OP_SYSCALL);
    let fuzz_pc = ELF_ENTRY_VA + code.len() as u64;
    // Per iteration: append 2 bytes to stdout, allocate an epoll fd, and grow/touch brk.
    push_mov_imm32(&mut code, OP_MOV_EAX, SYS_WRITE);
    push_mov_imm32(&mut code, OP_MOV_EDI, 1);
    push_mov_imm32(&mut code, OP_MOV_ESI, INPUT_VA as u32);
    push_mov_imm32(&mut code, OP_MOV_EDX, 2);
    code.extend_from_slice(&OP_SYSCALL);
    push_mov_imm32(&mut code, OP_MOV_EAX, SYS_EPOLL_CREATE1);
    push_mov_imm32(&mut code, OP_MOV_EDI, 0);
    code.extend_from_slice(&OP_SYSCALL);
    push_mov_imm32(&mut code, OP_MOV_EAX, SYS_BRK);
    push_mov_imm32(&mut code, OP_MOV_EDI, ITER_BRK);
    code.extend_from_slice(&OP_SYSCALL);
    // Without LinuxUserEnv reset, iter 2 skips mapping WARMUP_BRK and faults here.
    push_mov_imm32(&mut code, OP_MOV_EDI, WARMUP_BRK);
    code.extend_from_slice(&[0x88, 0x07]);
    if crash_on_g {
        push_mov_imm32(&mut code, OP_MOV_EDI, INPUT_VA as u32);
        code.extend_from_slice(&[0x80, 0x3f, b'G', 0x75, 0x07]);
        push_mov_imm32(&mut code, OP_MOV_EAX, CRASH_VA);
        code.extend_from_slice(&[0x88, 0x00]);
    }
    push_mov_imm32(&mut code, OP_MOV_EAX, SYS_EXIT_GROUP);
    push_mov_imm32(&mut code, OP_MOV_EDI, 0);
    code.extend_from_slice(&OP_SYSCALL);
    BuiltProgram { code, fuzz_pc }
}

#[test]
fn load_binary_attaches_live_linux_user_syscall_handler() {
    let dir = unique_test_dir("elf-linux");
    let elf_path = dir.join("tiny.elf");
    write_mini_elf(&elf_path, &[0xf4]);

    let dec = Arc::new(MiniX86Decoder {
        info: x86_mini_info(),
    });
    let mut emu = Emulator::new(dec, EmulatorConfig::default());
    let args = CliArgs {
        binary: Some(elf_path),
        ..CliArgs::default()
    };
    let linux_env = load_target_into_emulator(&mut emu, &args).expect("load elf");
    assert!(linux_env.is_some(), "expected LinuxEnvHandle");

    let res = invoke_x64_syscall(&mut emu, u64::from(SYS_EXIT_GROUP), 42);
    assert_eq!(res.exit, Some(42));
    let _rm = fs::remove_dir_all(&dir);
}

#[test]
fn binary_linux_env_resets_across_iterations_and_preserves_warmup() {
    let cases = [
        ResetCase {
            name: "ok.elf",
            crash_on_g: false,
            seeds: vec![b"AA".to_vec(), b"BB".to_vec()],
            enable_tmin: false,
        },
        ResetCase {
            name: "crash.elf",
            crash_on_g: true,
            seeds: vec![b"GXXX".to_vec()],
            enable_tmin: true,
        },
    ];
    let dir = unique_test_dir("elf-linux-reset");
    for case in cases {
        let elf_path = dir.join(case.name);
        let prog = build_syscall_program(case.crash_on_g);
        write_mini_elf(&elf_path, &prog.code);
        let mut emu = Emulator::new(
            Arc::new(MiniX86Decoder {
                info: x86_mini_info(),
            }),
            EmulatorConfig::default(),
        );
        let mut linux_env = load_target_into_emulator(
            &mut emu,
            &CliArgs {
                binary: Some(elf_path),
                ..CliArgs::default()
            },
        )
        .expect("load elf")
        .expect("expected LinuxEnvHandle");
        emu.mmu_mut()
            .map_range(
                Address::new(RAM, INPUT_VA),
                0x1000,
                PagePerm::RW | PagePerm::INIT,
            )
            .expect("map input");
        let cfg = FuzzStrategyConfig {
            max_iters: 16,
            enable_cmin: true,
            enable_tmin: case.enable_tmin,
            enable_jit: false,
            enable_calibration: false,
            enable_colorization: false,
            stop_on_first_crash: case.crash_on_g,
            run_until: Some(prog.fuzz_pc),
            ..FuzzStrategyConfig::default()
        };
        let target = InputTarget::Memory {
            addr: INPUT_VA,
            max_len: 8,
            len_reg: None,
            zero_terminate: false,
        };
        let report = run_fuzzer_with_reset(&mut emu, target, &case.seeds, &cfg, &mut linux_env)
            .expect("run_fuzzer_with_reset");
        if case.crash_on_g {
            assert!(report.crashes >= 1, "expected crash on 'G' input");
            assert_eq!(report.crashing_inputs, vec![b"G".to_vec()]);
        } else {
            assert_eq!(
                report.crashes, 0,
                "stale brk must not cause false-positive crashes"
            );
            assert!(report.executions >= 16);
        }
        let snap = linux_env.snapshot_current();
        assert!(
            snap.stdout().is_empty(),
            "stdout must not leak across iterations"
        );
        assert_eq!(
            snap.exit_code(),
            None,
            "exit_code must reset after iterations"
        );
        let brk_now = invoke_x64_syscall(&mut emu, u64::from(SYS_BRK), 0).ret;
        assert_eq!(
            brk_now,
            u64::from(WARMUP_BRK),
            "warmup brk must persist; iter brk must reset"
        );
        let fd_now = invoke_x64_syscall(&mut emu, u64::from(SYS_EPOLL_CREATE1), 0).ret;
        assert_eq!(fd_now, FIRST_DYNAMIC_FD, "emulated fd allocator must reset");
    }
    let _rm = fs::remove_dir_all(&dir);
}

#[test]
fn run_fuzzer_with_reset_aborts_on_restore_failure() {
    struct FailingReset {
        restores: usize,
    }
    impl IterationReset for FailingReset {
        fn capture_baseline(&mut self) -> Result<(), FuzzError> {
            Ok(())
        }
        fn restore_baseline(&mut self) -> Result<(), FuzzError> {
            self.restores += 1;
            Err(FuzzError::Snapshot("simulated poisoned env".to_string()))
        }
    }

    let mut emu = Emulator::new(
        Arc::new(MiniX86Decoder {
            info: x86_mini_info(),
        }),
        EmulatorConfig::default(),
    );
    emu.mmu_mut()
        .map_range(
            Address::new(RAM, ELF_ENTRY_VA),
            0x1000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map code");
    emu.mmu_mut()
        .write_bytes(Address::new(RAM, ELF_ENTRY_VA), &[0xf4])
        .expect("write hlt");
    emu.mmu_mut()
        .map_range(
            Address::new(RAM, INPUT_VA),
            0x1000,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("map input");
    emu.set_pc(Address::new(RAM, ELF_ENTRY_VA));
    let mut failing = FailingReset { restores: 0 };
    let cfg = FuzzStrategyConfig {
        max_iters: 8,
        enable_jit: false,
        enable_calibration: false,
        enable_colorization: false,
        ..FuzzStrategyConfig::default()
    };
    let err = run_fuzzer_with_reset(
        &mut emu,
        InputTarget::Memory {
            addr: INPUT_VA,
            max_len: 8,
            len_reg: None,
            zero_terminate: false,
        },
        &[b"AA".to_vec()],
        &cfg,
        &mut failing,
    )
    .expect_err("restore failure must abort fuzz run");
    assert!(
        matches!(err, FuzzError::Snapshot(_)),
        "unexpected error: {err}"
    );
    assert_eq!(
        failing.restores, 1,
        "must stop immediately after first restore failure"
    );
}

#[cfg(unix)]
#[test]
fn secure_mode_rejects_leaf_and_ancestor_symlink_binary() {
    use std::os::unix::fs::symlink;

    let dir = unique_test_dir("elf-secure-sym");
    let real_sub = dir.join("real_sub");
    fs::create_dir_all(&real_sub).expect("mkdir");
    let elf_path = real_sub.join("tiny.elf");
    write_mini_elf(&elf_path, &[0xf4]);

    let leaf_link = dir.join("leaf.elf");
    symlink(&elf_path, &leaf_link).expect("leaf symlink");

    let dir_link = dir.join("link_sub");
    symlink(&real_sub, &dir_link).expect("dir symlink");
    let via_ancestor_link = dir_link.join("tiny.elf");

    let secure_cfg = FuzzStrategyConfig {
        secure: true,
        ..FuzzStrategyConfig::default()
    };

    for bad_path in [leaf_link, via_ancestor_link] {
        let mut emu = Emulator::new(
            Arc::new(MiniX86Decoder {
                info: x86_mini_info(),
            }),
            EmulatorConfig::default(),
        );
        let args = CliArgs {
            binary: Some(bad_path.clone()),
            cfg: secure_cfg.clone(),
            ..CliArgs::default()
        };
        let Err(err) = load_target_into_emulator(&mut emu, &args) else {
            panic!(
                "expected --secure symlink rejection for {}",
                bad_path.display()
            );
        };
        assert!(
            err.to_string().contains("symlink"),
            "expected symlink error for {}, got {err}",
            bad_path.display()
        );
    }

    // Real non-symlink binary still loads cleanly under --secure.
    let mut emu_ok = Emulator::new(
        Arc::new(MiniX86Decoder {
            info: x86_mini_info(),
        }),
        EmulatorConfig::default(),
    );
    let ok_args = CliArgs {
        binary: Some(elf_path),
        cfg: secure_cfg,
        ..CliArgs::default()
    };
    assert!(load_target_into_emulator(&mut emu_ok, &ok_args).is_ok());
    let _rm = fs::remove_dir_all(&dir);
}

// SPDX-License-Identifier: MIT OR Apache-2.0
//! (c) Extra Linux ABI dispatch (i386, MIPS O32/N64, PPC64, LoongArch64) through the shared core.

use super::*;

// ---------------------------------------------------------------------------------------------
// (c) extra Linux ABI dispatch (i386, MIPS O32/N64, PPC64, LoongArch64)
// ---------------------------------------------------------------------------------------------

/// One ABI under test: `write(1, "hi", 2)`, `getpid()`, and a failing `openat`/`open` are
/// dispatched through the shared [`LinuxUserEnv`] core and checked against the ABI's
/// return/error-flag convention.
struct AbiProbe<'a> {
    isa: IsaInfo,
    regs: SysRegs<'a>,
    nr_write: u64,
    nr_getpid: u64,
    nr_open: u64,
    open_is_openat: bool,
    err_flag: Option<&'a str>,
}

fn run_abi_probe(probe: &AbiProbe<'_>) {
    let isa = &probe.isa;
    let mut env = LinuxUserEnv::new();
    let mut cpu = CpuState::new(isa);
    let mut mmu = scratch_mmu();
    mmu_put(&mut mmu, DATA_BUF, b"hi");
    // A valid user stack: MIPS O32 always loads syscall args 5/6 from it (EFAULT otherwise).
    if isa.registers.by_name("sp").is_some() {
        cpu.set_reg(isa, "sp", u128::from(SCRATCH + 0x8000))
            .expect("sp");
    }
    let call = |env: &mut LinuxUserEnv, cpu: &mut CpuState, mmu: &mut SoftMmu, nr, args: &[u64]| {
        syscall(env, cpu, mmu, isa, &probe.regs, nr, args)
    };
    let flag = |cpu: &CpuState| {
        probe
            .err_flag
            .map(|r| cpu.get_reg(isa, r).expect("flag") as u64)
    };
    assert_eq!(
        call(
            &mut env,
            &mut cpu,
            &mut mmu,
            probe.nr_write,
            &[1, DATA_BUF, 2]
        ),
        2
    );
    assert_eq!(env.stdout(), b"hi");
    assert_eq!(flag(&cpu).unwrap_or(0), 0, "success clears the error flag");
    assert_eq!(
        call(&mut env, &mut cpu, &mut mmu, probe.nr_getpid, &[]),
        1000
    );
    put_cstr(&mut mmu, PATH_BUF, "/no/such/file");
    let open_args: &[u64] = if probe.open_is_openat {
        &[AT_FDCWD, PATH_BUF, O_RDONLY, 0]
    } else {
        &[PATH_BUF, O_RDONLY, 0]
    };
    let ret = call(&mut env, &mut cpu, &mut mmu, probe.nr_open, open_args);
    match probe.err_flag {
        Some(_) => {
            assert_eq!(ret, -ENOENT, "flag ABIs return a positive errno");
            assert_eq!(flag(&cpu), Some(1));
        }
        None => assert_eq!(ret, ENOENT),
    }
}

#[test]
fn ext_abi_i386_int80_dispatch() {
    let isa = mock_isa(&MockIsa {
        lang: "x86:LE:32:default",
        arch: ArchId::X86,
        endian: Endianness::Little,
        addr_bits: 32,
        regs: &[
            ("EAX", 0, 4),
            ("EBX", 4, 4),
            ("ECX", 8, 4),
            ("EDX", 12, 4),
            ("ESI", 16, 4),
            ("EDI", 20, 4),
            ("EBP", 24, 4),
            ("ESP", 28, 4),
            ("EIP", 32, 4),
            ("GS_OFFSET", 36, 4),
        ],
        pc: "EIP",
        sp: "ESP",
    });
    run_abi_probe(&AbiProbe {
        isa,
        regs: SysRegs {
            num: "EAX",
            args: &["EBX", "ECX", "EDX", "ESI", "EDI", "EBP"],
            ret: "EAX",
        },
        nr_write: 4,
        nr_getpid: 20,
        nr_open: 5,
        open_is_openat: false,
        err_flag: None,
    });
}

const MIPS_REGS: &[(&str, u64, u32)] = &[
    ("v0", 0, 8),
    ("v1", 8, 8),
    ("a0", 16, 8),
    ("a1", 24, 8),
    ("a2", 32, 8),
    ("a3", 40, 8),
    ("t0", 48, 8),
    ("t1", 56, 8),
    ("sp", 64, 8),
    ("pc", 72, 8),
];

#[test]
fn ext_abi_mips_o32_be_dispatch_with_stack_args() {
    let isa = mock_isa(&MockIsa {
        lang: "MIPS:BE:32:default",
        arch: ArchId::Mips32,
        endian: Endianness::Big,
        addr_bits: 32,
        regs: MIPS_REGS,
        pc: "pc",
        sp: "sp",
    });
    let regs = SysRegs {
        num: "v0",
        args: &["a0", "a1", "a2", "a3"],
        ret: "v0",
    };
    run_abi_probe(&AbiProbe {
        isa: isa.clone(),
        regs: SysRegs { ..regs },
        nr_write: 4004,
        nr_getpid: 4020,
        nr_open: 4288,
        open_is_openat: true,
        err_flag: Some("a3"),
    });
    // O32 mmap: args 5/6 (`fd = -1`, `offset = 0`) live at sp+16/sp+20; MIPS MAP_ANONYMOUS.
    const MIPS_MAP_ANON: u64 = 0x800;
    let mut env = LinuxUserEnv::new();
    let mut cpu = CpuState::new(&isa);
    let mut mmu = scratch_mmu();
    let sp = SCRATCH + 0x8000;
    cpu.set_reg(&isa, "sp", u128::from(sp)).expect("sp");
    mmu.write_int(
        Address::new(RAM, sp + 16),
        u128::from(u32::MAX),
        4,
        Endianness::Big,
    )
    .expect("fd slot");
    mmu.write_int(Address::new(RAM, sp + 20), 0, 4, Endianness::Big)
        .expect("off slot");
    let base = syscall(
        &mut env,
        &mut cpu,
        &mut mmu,
        &isa,
        &regs,
        4090,
        &[0, 0x2000, 3, MAP_PRIVATE | MIPS_MAP_ANON],
    );
    assert!(base > 0, "o32 anonymous mmap: {base}");
    assert_eq!(cpu.get_reg(&isa, "a3").expect("a3"), 0);
    mmu_put(&mut mmu, base as u64, b"rw");
}

#[test]
fn ext_abi_mips_n64_dispatch() {
    let isa = mock_isa(&MockIsa {
        lang: "MIPS:LE:64:default",
        arch: ArchId::Mips64,
        endian: Endianness::Little,
        addr_bits: 64,
        regs: MIPS_REGS,
        pc: "pc",
        sp: "sp",
    });
    run_abi_probe(&AbiProbe {
        isa,
        regs: SysRegs {
            num: "v0",
            args: &["a0", "a1", "a2", "a3", "t0", "t1"],
            ret: "v0",
        },
        nr_write: 5001,
        nr_getpid: 5038,
        nr_open: 5247,
        open_is_openat: true,
        err_flag: Some("a3"),
    });
}

#[test]
fn ext_abi_ppc64_dispatch_sets_cr0_so() {
    let isa = mock_isa(&MockIsa {
        lang: "PowerPC:BE:64:default",
        arch: ArchId::Custom(21),
        endian: Endianness::Big,
        addr_bits: 64,
        regs: &[
            ("r0", 0, 8),
            ("r1", 8, 8),
            ("r3", 24, 8),
            ("r4", 32, 8),
            ("r5", 40, 8),
            ("r6", 48, 8),
            ("r7", 56, 8),
            ("r8", 64, 8),
            ("pc", 72, 8),
            ("cr0", 80, 1),
        ],
        pc: "pc",
        sp: "r1",
    });
    run_abi_probe(&AbiProbe {
        isa,
        regs: SysRegs {
            num: "r0",
            args: &["r3", "r4", "r5", "r6", "r7", "r8"],
            ret: "r3",
        },
        nr_write: 4,
        nr_getpid: 20,
        nr_open: 286,
        open_is_openat: true,
        err_flag: Some("cr0"),
    });
}

#[test]
fn ext_abi_loongarch64_dispatch() {
    let isa = mock_isa(&MockIsa {
        lang: "Loongarch:LE:64:lp64d",
        arch: ArchId::Custom(258),
        endian: Endianness::Little,
        addr_bits: 64,
        regs: &[
            ("a0", 0, 8),
            ("a1", 8, 8),
            ("a2", 16, 8),
            ("a3", 24, 8),
            ("a4", 32, 8),
            ("a5", 40, 8),
            ("a7", 56, 8),
            ("sp", 64, 8),
            ("pc", 72, 8),
        ],
        pc: "pc",
        sp: "sp",
    });
    run_abi_probe(&AbiProbe {
        isa,
        regs: SysRegs {
            num: "a7",
            args: &["a0", "a1", "a2", "a3", "a4", "a5"],
            ret: "a0",
        },
        nr_write: 64,
        nr_getpid: 172,
        nr_open: 56,
        open_is_openat: true,
        err_flag: None,
    });
}

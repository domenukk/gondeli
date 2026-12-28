// SPDX-License-Identifier: MIT OR Apache-2.0
//! Review hardening: MIPS errno/pipe/TLS conventions, 32-bit `pread64`/`lseek` argument
//! decoding, `getrlimit` widths, `brk` never overwriting mappings, the `mmap` cursor skipping
//! images, PPC64 ELFv1/ELFv2 entry registers, and loader fail-closed checks.

use super::*;

const MIPS_O32_REGS: &[(&str, u64, u32)] = &[
    ("v0", 0, 4),
    ("v1", 4, 4),
    ("a0", 8, 4),
    ("a1", 12, 4),
    ("a2", 16, 4),
    ("a3", 20, 4),
    ("sp", 24, 4),
    ("pc", 28, 4),
];

const O32: SysRegs<'static> = SysRegs {
    num: "v0",
    args: &["a0", "a1", "a2", "a3"],
    ret: "v0",
};

const I386: SysRegs<'static> = SysRegs {
    num: "EAX",
    args: &["EBX", "ECX", "EDX", "ESI", "EDI", "EBP"],
    ret: "EAX",
};

const O32_NR_PIPE: u64 = 4042;
const O32_NR_GETRLIMIT: u64 = 4076;
const O32_NR_CLONE: u64 = 4120;
const O32_NR_PREAD64: u64 = 4200;
const O32_NR_OPENAT: u64 = 4288;
const O32_NR_UNMAPPED: u64 = 4999;
const I386_NR_OPEN: u64 = 5;
const I386_NR_LSEEK: u64 = 19;
const I386_NR_PREAD64: u64 = 180;
const I386_NR_SET_THREAD_AREA: u64 = 243;
const PPC64_NR_UGETRLIMIT: u64 = 190;
const X64_NR_BRK: u64 = 12;
const MIPS_ENOSYS: u64 = 89;
const EINVAL: i64 = -22;
const CLONE_VM_THREAD_SETTLS: u64 = 0x0000_0100 | 0x0001_0000 | 0x0008_0000;
const SEEK_END: u64 = 2;
const PROT_RW: u64 = 3;
const MAP_ANON: u64 = 0x20;
const EM_PPC64: u16 = 21;
const GUEST_FILE: &str = "/data/blob.bin";
/// Mapped user stack pointer for O32 calls (args 5/6 are always loaded from it).
const O32_STACK: u64 = SCRATCH + 0x8000;

fn o32_isa() -> IsaInfo {
    mock_isa(&MockIsa {
        lang: "MIPS:BE:32:default",
        arch: ArchId::Mips32,
        endian: Endianness::Big,
        addr_bits: 32,
        regs: MIPS_O32_REGS,
        pc: "pc",
        sp: "sp",
    })
}

fn i386_isa() -> IsaInfo {
    mock_isa(&MockIsa {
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
    })
}

/// 8 KiB guest file whose byte at offset `i` is `i / 0x1000` (page index).
fn blob() -> Vec<u8> {
    let mut data = vec![0u8; 0x2000];
    data[0x1000..].fill(1);
    data
}

#[test]
fn mips_errno_renumbering_pipe_in_v0_v1_and_tls_fail_closed() {
    let isa = o32_isa();
    let mut env = LinuxUserEnv::new();
    let mut cpu = CpuState::new(&isa);
    let mut mmu = scratch_mmu();
    cpu.set_reg(&isa, "sp", u128::from(O32_STACK)).expect("sp");
    // Unknown syscall: generic ENOSYS (38) must surface as MIPS ENOSYS (89) with a3 = 1.
    let ret = syscall(
        &mut env,
        &mut cpu,
        &mut mmu,
        &isa,
        &O32,
        O32_NR_UNMAPPED,
        &[],
    );
    assert_eq!(ret as u64, MIPS_ENOSYS);
    assert_eq!(cpu.get_reg(&isa, "a3").expect("a3"), 1);
    // pipe(): read end in v0, write end in v1, no user pointer.
    let rfd = syscall(&mut env, &mut cpu, &mut mmu, &isa, &O32, O32_NR_PIPE, &[0]);
    assert!(rfd >= 3, "pipe: {rfd}");
    assert_eq!(cpu.get_reg(&isa, "a3").expect("a3"), 0);
    assert_eq!(cpu.get_reg(&isa, "v1").expect("v1") as i64, rfd + 1);
    // clone(CLONE_SETTLS) cannot model MIPS UserLocal TLS: fail closed.
    let ret = syscall(
        &mut env,
        &mut cpu,
        &mut mmu,
        &isa,
        &O32,
        O32_NR_CLONE,
        &[CLONE_VM_THREAD_SETTLS, 0, 0, 0],
    );
    assert_eq!(ret as u64, MIPS_ENOSYS);
    assert_eq!(cpu.get_reg(&isa, "a3").expect("a3"), 1);
    // O32 getrlimit: two 32-bit words, RLIM_INFINITY = 0x7fffffff.
    let ret = syscall(
        &mut env,
        &mut cpu,
        &mut mmu,
        &isa,
        &O32,
        O32_NR_GETRLIMIT,
        &[3, DATA_BUF],
    );
    assert_eq!(ret, 0);
    assert_eq!(
        read_mem(&mut mmu, DATA_BUF + 4, 4),
        [0x7f, 0xff, 0xff, 0xff]
    );
}

#[test]
fn o32_pread64_reads_aligned_stack_pair_and_faults_on_bad_stack() {
    let isa = o32_isa();
    let mut env = LinuxUserEnv::new();
    env.register_guest_file(GUEST_FILE, blob());
    let mut cpu = CpuState::new(&isa);
    let mut mmu = scratch_mmu();
    let sp = O32_STACK;
    cpu.set_reg(&isa, "sp", u128::from(sp)).expect("sp");
    put_cstr(&mut mmu, PATH_BUF, GUEST_FILE);
    let fd = syscall(
        &mut env,
        &mut cpu,
        &mut mmu,
        &isa,
        &O32,
        O32_NR_OPENAT,
        &[AT_FDCWD as u32 as u64, PATH_BUF, O_RDONLY, 0],
    );
    assert_eq!(cpu.get_reg(&isa, "a3").expect("a3"), 0, "openat succeeded");
    assert!(fd >= 3, "openat: {fd}");
    // Big-endian O32: a3 is padding, offset high word at sp+16, low word at sp+20.
    mmu.write_int(Address::new(RAM, sp + 16), 0, 4, Endianness::Big)
        .expect("hi");
    mmu.write_int(Address::new(RAM, sp + 20), 0x1000, 4, Endianness::Big)
        .expect("lo");
    let n = syscall(
        &mut env,
        &mut cpu,
        &mut mmu,
        &isa,
        &O32,
        O32_NR_PREAD64,
        &[fd as u64, DATA_BUF, 4, 0],
    );
    assert_eq!(n, 4);
    assert_eq!(read_mem(&mut mmu, DATA_BUF, 4), [1, 1, 1, 1]);
    // An unmapped stack slot is EFAULT (MIPS 14, flagged), not a silent zero.
    cpu.set_reg(&isa, "sp", u128::from(0x7000_0000u32))
        .expect("sp");
    let ret = syscall(
        &mut env,
        &mut cpu,
        &mut mmu,
        &isa,
        &O32,
        O32_NR_PREAD64,
        &[fd as u64, DATA_BUF, 4, 0],
    );
    assert_eq!(ret, 14);
    assert_eq!(cpu.get_reg(&isa, "a3").expect("a3"), 1);
}

#[test]
fn i386_pread64_pair_signed_lseek_and_set_thread_area_validation() {
    let isa = i386_isa();
    let mut env = LinuxUserEnv::new();
    env.register_guest_file(GUEST_FILE, blob());
    let mut cpu = CpuState::new(&isa);
    let mut mmu = scratch_mmu();
    put_cstr(&mut mmu, PATH_BUF, GUEST_FILE);
    let fd = syscall(
        &mut env,
        &mut cpu,
        &mut mmu,
        &isa,
        &I386,
        I386_NR_OPEN,
        &[PATH_BUF, O_RDONLY, 0],
    );
    assert!(fd >= 3, "open: {fd}");
    // pread64(fd, buf, count, off_lo, off_hi).
    let n = syscall(
        &mut env,
        &mut cpu,
        &mut mmu,
        &isa,
        &I386,
        I386_NR_PREAD64,
        &[fd as u64, DATA_BUF, 2, 0x1ffe, 0],
    );
    assert_eq!(n, 2);
    assert_eq!(read_mem(&mut mmu, DATA_BUF, 2), [1, 1]);
    // lseek(fd, -4, SEEK_END) with a 32-bit off_t.
    let pos = syscall(
        &mut env,
        &mut cpu,
        &mut mmu,
        &isa,
        &I386,
        I386_NR_LSEEK,
        &[fd as u64, u64::from((-4i32) as u32), SEEK_END],
    );
    assert_eq!(pos, 0x2000 - 4);
    // set_thread_area: entry -1 allocates GDT slot 6; out-of-range slots are EINVAL.
    let desc = DATA_BUF + 0x100;
    mmu_put(&mut mmu, desc, &u32::MAX.to_le_bytes());
    mmu_put(&mut mmu, desc + 4, &0x1234_5000u32.to_le_bytes());
    mmu_put(&mut mmu, desc + 12, &0u32.to_le_bytes());
    let args = [desc];
    let ret = syscall(
        &mut env,
        &mut cpu,
        &mut mmu,
        &isa,
        &I386,
        I386_NR_SET_THREAD_AREA,
        &args,
    );
    assert_eq!(ret, 0);
    assert_eq!(read_mem(&mut mmu, desc, 4), 6u32.to_le_bytes());
    assert_eq!(cpu.seg_bases.gs_base, 0x1234_5000);
    mmu_put(&mut mmu, desc, &0u32.to_le_bytes());
    let ret = syscall(
        &mut env,
        &mut cpu,
        &mut mmu,
        &isa,
        &I386,
        I386_NR_SET_THREAD_AREA,
        &args,
    );
    assert_eq!(ret, EINVAL);
}

#[test]
fn ppc64_getrlimit_writes_two_u64_words() {
    let isa = mock_isa(&MockIsa {
        lang: "PowerPC:BE:64:default",
        arch: ArchId::Custom(u32::from(EM_PPC64)),
        endian: Endianness::Big,
        addr_bits: 64,
        regs: PPC64_REGS,
        pc: "pc",
        sp: "r1",
    });
    let regs = SysRegs {
        num: "r0",
        args: &["r3", "r4", "r5", "r6", "r7", "r8"],
        ret: "r3",
    };
    let mut env = LinuxUserEnv::new();
    let mut cpu = CpuState::new(&isa);
    let mut mmu = scratch_mmu();
    let ret = syscall(
        &mut env,
        &mut cpu,
        &mut mmu,
        &isa,
        &regs,
        PPC64_NR_UGETRLIMIT,
        &[3, DATA_BUF],
    );
    assert_eq!(ret, 0);
    assert_eq!(
        read_mem(&mut mmu, DATA_BUF, 16),
        [
            0, 0, 0, 0, 0, 0x80, 0, 0, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff
        ]
    );
}

#[test]
fn brk_never_overwrites_existing_mappings_and_regrows_after_shrink() {
    let mut h_env = LinuxUserEnv::new();
    let isa = x64_isa();
    let mut cpu = CpuState::new(&isa);
    let mut mmu = scratch_mmu();
    let base = DEFAULT_BRK_BASE;
    // Simulated interpreter page just above the initial break.
    mmu.map_range(
        Address::new(RAM, base + 0x3000),
        0x1000,
        PagePerm::RX | PagePerm::INIT,
    )
    .expect("map ld.so page");
    mmu.write_bytes_raw(Address::new(RAM, base + 0x3000), b"LDSO", true)
        .expect("ld.so bytes");
    let mut brk = |req: u64| {
        syscall(
            &mut h_env,
            &mut cpu,
            &mut mmu,
            &isa,
            &X64,
            X64_NR_BRK,
            &[req],
        )
    };
    assert_eq!(brk(0) as u64, base);
    assert_eq!(brk(base + 0x2000) as u64, base + 0x2000);
    assert_eq!(
        brk(base + 0x5000) as u64,
        base + 0x2000,
        "growth into ld.so refused"
    );
    assert_eq!(brk(base + 0x1000) as u64, base + 0x1000, "shrink");
    assert_eq!(
        brk(base + 0x2000) as u64,
        base + 0x2000,
        "regrow after shrink"
    );
    assert_eq!(read_mem(&mut mmu, base + 0x3000, 4), b"LDSO");
}

#[test]
fn static_image_in_mmap_window_is_never_handed_out_again() {
    let isa = x64_isa();
    let image_base = DEFAULT_MMAP_BASE;
    let payload = [0xc3u8; 0x10];
    let total = (EHDR64 + PHDR64 + payload.len()) as u64;
    let image = make_elf64(
        2,
        &[Phdr {
            p_type: PT_LOAD,
            flags: 5,
            off: 0,
            vaddr: image_base,
            filesz: total,
            memsz: 0x2000,
        }],
        &payload,
        image_base + (EHDR64 + PHDR64) as u64,
    );
    let mut env = LinuxUserEnv::new();
    let mut cpu = CpuState::new(&isa);
    let mut mmu = scratch_mmu();
    env.load_elf_executable(
        &mut cpu,
        &mut mmu,
        &isa,
        &ElfExecRequest {
            image: &image,
            argv: &["s"],
            envp: &[],
        },
    )
    .expect("static load");
    let anon = syscall(
        &mut env,
        &mut cpu,
        &mut mmu,
        &isa,
        &X64,
        NR_MMAP,
        &[0, 0x1000, PROT_RW, MAP_PRIVATE | MAP_ANON, u64::MAX, 0],
    ) as u64;
    assert!(
        anon >= image_base + 0x2000,
        "mmap {anon:#x} overlaps the image"
    );
    assert_eq!(read_mem(&mut mmu, image_base, 4), b"\x7fELF");
}

#[test]
fn loader_fails_closed_on_custom_isa_and_stack_overlap() {
    let image = interp_image();
    let custom = mock_isa(&MockIsa {
        lang: "Toy:LE:64:default",
        arch: ArchId::Custom(99),
        endian: Endianness::Little,
        addr_bits: 64,
        regs: &[("pc", 0, 8), ("sp", 8, 8)],
        pc: "pc",
        sp: "sp",
    });
    let mut env = LinuxUserEnv::new();
    let mut cpu = CpuState::new(&custom);
    let mut mmu = SoftMmu::new();
    let req = ElfExecRequest {
        image: &image,
        argv: &["x"],
        envp: &[],
    };
    assert_eq!(
        env.load_elf_executable(&mut cpu, &mut mmu, &custom, &req),
        Err(ElfLoadError::BadMainImage { errno: -8 })
    );
    let isa = x64_isa();
    let on_stack = make_elf64(
        2,
        &[Phdr {
            p_type: PT_LOAD,
            flags: 5,
            off: 0,
            vaddr: DEFAULT_STACK_TOP - 0x1000,
            filesz: 0x100,
            memsz: 0x100,
        }],
        &[0u8; 0x100],
        DEFAULT_STACK_TOP - 0x1000,
    );
    let mut cpu = CpuState::new(&isa);
    let req = ElfExecRequest {
        image: &on_stack,
        argv: &["x"],
        envp: &[],
    };
    assert_eq!(
        env.load_elf_executable(&mut cpu, &mut mmu, &isa, &req),
        Err(ElfLoadError::BadMainImage { errno: -12 })
    );
}

const PPC64_REGS: &[(&str, u64, u32)] = &[
    ("r0", 0, 8),
    ("r1", 8, 8),
    ("r2", 16, 8),
    ("r3", 24, 8),
    ("r4", 32, 8),
    ("r5", 40, 8),
    ("r6", 48, 8),
    ("r7", 56, 8),
    ("r8", 64, 8),
    ("r12", 96, 8),
    ("r13", 104, 8),
    ("pc", 112, 8),
    ("cr0", 120, 1),
];

fn ppc64_image(big_endian: bool, flags: u32, entry_off: u64, payload: &[u8]) -> Vec<u8> {
    let vaddr = 0x1000_0000u64;
    let total = (EHDR64 + PHDR64 + payload.len()) as u64;
    make_elf64_for(
        &ElfSpec {
            e_type: 2,
            machine: EM_PPC64,
            big_endian,
            flags,
            entry: vaddr + entry_off,
        },
        &[Phdr {
            p_type: PT_LOAD,
            flags: 5,
            off: 0,
            vaddr,
            filesz: total,
            memsz: total,
        }],
        payload,
    )
}

#[test]
fn ppc64_entry_abi_v1_descriptor_and_v2_r12() {
    let hdr = (EHDR64 + PHDR64) as u64;
    let vaddr = 0x1000_0000u64;
    // ELFv1 (BE): e_entry points at a function descriptor {entry, toc, env}.
    let mut desc = Vec::new();
    desc.extend_from_slice(&(vaddr + 0x200).to_be_bytes());
    desc.extend_from_slice(&0x1008_8000u64.to_be_bytes());
    desc.extend_from_slice(&0u64.to_be_bytes());
    let v1 = ppc64_image(true, 1, hdr, &desc);
    let be_isa = mock_isa(&MockIsa {
        lang: "PowerPC:BE:64:default",
        arch: ArchId::Custom(u32::from(EM_PPC64)),
        endian: Endianness::Big,
        addr_bits: 64,
        regs: PPC64_REGS,
        pc: "pc",
        sp: "r1",
    });
    let mut env = LinuxUserEnv::new();
    let mut cpu = CpuState::new(&be_isa);
    let mut mmu = SoftMmu::new();
    let report = env
        .load_elf_executable(
            &mut cpu,
            &mut mmu,
            &be_isa,
            &ElfExecRequest {
                image: &v1,
                argv: &["v1"],
                envp: &[],
            },
        )
        .expect("ELFv1 load");
    assert_eq!(report.initial_pc, vaddr + 0x200);
    assert_eq!(cpu.pc.offset, vaddr + 0x200);
    assert_eq!(cpu.get_reg(&be_isa, "r2").expect("r2"), 0x1008_8000);
    // ELFv2 (LE): start at e_entry with r12 = e_entry.
    let v2 = ppc64_image(false, 2, hdr, &[0u8; 16]);
    let le_isa = mock_isa(&MockIsa {
        lang: "PowerPC:LE:64:default",
        arch: ArchId::Custom(u32::from(EM_PPC64)),
        endian: Endianness::Little,
        addr_bits: 64,
        regs: PPC64_REGS,
        pc: "pc",
        sp: "r1",
    });
    let mut env = LinuxUserEnv::new();
    let mut cpu = CpuState::new(&le_isa);
    let mut mmu = SoftMmu::new();
    let report = env
        .load_elf_executable(
            &mut cpu,
            &mut mmu,
            &le_isa,
            &ElfExecRequest {
                image: &v2,
                argv: &["v2"],
                envp: &[],
            },
        )
        .expect("ELFv2 load");
    assert_eq!(report.initial_pc, vaddr + hdr);
    assert_eq!(
        cpu.get_reg(&le_isa, "r12").expect("r12"),
        u128::from(vaddr + hdr)
    );
}

#[test]
fn et_exec_interpreter_maps_at_its_link_address_or_fails_closed() {
    let isa = x64_isa();
    let link = 0x5000_0000u64;
    let payload = [0xccu8; 0x40];
    let total = (EHDR64 + PHDR64 + payload.len()) as u64;
    let exec_interp = make_elf64(
        2,
        &[Phdr {
            p_type: PT_LOAD,
            flags: 5,
            off: 0,
            vaddr: link,
            filesz: total,
            memsz: total,
        }],
        &payload,
        link + 0x40,
    );
    let main = dynamic_main_image();
    let req = ElfExecRequest {
        image: &main,
        argv: &["m"],
        envp: &[],
    };
    let mut env = LinuxUserEnv::new();
    env.register_guest_file(INTERP_PATH, exec_interp);
    let mut cpu = CpuState::new(&isa);
    let mut mmu = SoftMmu::new();
    let report = env
        .load_elf_executable(&mut cpu, &mut mmu, &isa, &req)
        .expect("ET_EXEC interpreter");
    assert_eq!(report.interp_base, Some(link));
    assert_eq!(report.initial_pc, link + 0x40);
    // The link address is already taken: fail closed instead of overwriting it.
    let mut env = LinuxUserEnv::new();
    env.register_guest_file(INTERP_PATH, read_mem(&mut mmu, link, total as usize));
    let mut cpu = CpuState::new(&isa);
    assert!(matches!(
        env.load_elf_executable(&mut cpu, &mut mmu, &isa, &req),
        Err(ElfLoadError::BadInterpreter { errno: -12, .. })
    ));
}

#[test]
fn i386_clone_settls_requires_an_allocated_tls_slot() {
    const I386_NR_CLONE: u64 = 120;
    let isa = i386_isa();
    let mut env = LinuxUserEnv::new();
    let mut cpu = CpuState::new(&isa);
    let mut mmu = scratch_mmu();
    let desc = DATA_BUF + 0x200;
    // entry_number = -1 (unallocated) is rejected for clone, unlike set_thread_area.
    mmu_put(&mut mmu, desc, &u32::MAX.to_le_bytes());
    mmu_put(&mut mmu, desc + 4, &0x2222_0000u32.to_le_bytes());
    mmu_put(&mut mmu, desc + 12, &0u32.to_le_bytes());
    let ret = syscall(
        &mut env,
        &mut cpu,
        &mut mmu,
        &isa,
        &I386,
        I386_NR_CLONE,
        &[CLONE_VM_THREAD_SETTLS, 0, 0, desc, 0],
    );
    assert_eq!(ret, EINVAL);
    // A valid slot spawns the thread (child TID returned to the parent).
    mmu_put(&mut mmu, desc, &6u32.to_le_bytes());
    let tid = syscall(
        &mut env,
        &mut cpu,
        &mut mmu,
        &isa,
        &I386,
        I386_NR_CLONE,
        &[CLONE_VM_THREAD_SETTLS, 0, 0, desc, 0],
    );
    assert!(tid > 1000, "clone tid: {tid}");
}

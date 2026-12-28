//! Offline integration tests for Gondeli v2-Ultra `gndli-emu` features:
//! dynamic taint tracking, MTE-lite, live `VaTranslator` paging, Linux static-ELF
//! syscalls/`auxv`, `ElfAuxvInfo`, and SSE2/NEON/ARM-MRC userops.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
use gndli_emu::{
    AT_CLKTCK, AT_ENTRY, AT_EXECFN, AT_HWCAP, AT_PHDR, AT_PHENT, AT_PHNUM, AT_SECURE, ElfAuxvInfo,
    EmuExit, Emulator, EmulatorConfig, LinuxUserEnv, MemAccessFault, MemFaultKind, MteLite,
    PagePerm, SanitizerKind, SoftMmu, SyscallHandler, SyscallKind, VaAccess, VaTranslation,
    VaTranslator,
};
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, RegisterDef, RegisterMap,
    SleighError, SpaceDef, UserOpId,
};

const RAM: AddressSpaceId = AddressSpaceId(0);
const CONST: AddressSpaceId = AddressSpaceId(1);
const REG: AddressSpaceId = AddressSpaceId(2);
const UNIQUE: AddressSpaceId = AddressSpaceId(3);

fn vn(space: AddressSpaceId, offset: u64, size: u32) -> Varnode {
    Varnode {
        space,
        offset,
        size,
    }
}

fn pcode(op: PcodeOp, output: Option<Varnode>, inputs: Vec<Varnode>) -> PcodeInst {
    PcodeInst {
        op,
        output,
        inputs,
        target_space: None,
        user_op: None,
    }
}

fn build_isa(arch: ArchId, user_ops: Vec<String>) -> IsaInfo {
    let mut defs = vec![
        RegisterDef {
            name: "RAX".into(),
            offset: 0,
            size: 8,
        },
        RegisterDef {
            name: "RDI".into(),
            offset: 8,
            size: 8,
        },
        RegisterDef {
            name: "RSI".into(),
            offset: 16,
            size: 8,
        },
        RegisterDef {
            name: "RDX".into(),
            offset: 24,
            size: 8,
        },
        RegisterDef {
            name: "R10".into(),
            offset: 32,
            size: 8,
        },
        RegisterDef {
            name: "R8".into(),
            offset: 40,
            size: 8,
        },
        RegisterDef {
            name: "R9".into(),
            offset: 48,
            size: 8,
        },
        RegisterDef {
            name: "RSP".into(),
            offset: 56,
            size: 8,
        },
        RegisterDef {
            name: "PC".into(),
            offset: 64,
            size: 8,
        },
        RegisterDef {
            name: "x0".into(),
            offset: 8,
            size: 8,
        },
        RegisterDef {
            name: "x1".into(),
            offset: 16,
            size: 8,
        },
        RegisterDef {
            name: "x2".into(),
            offset: 24,
            size: 8,
        },
        RegisterDef {
            name: "x3".into(),
            offset: 32,
            size: 8,
        },
        RegisterDef {
            name: "x4".into(),
            offset: 40,
            size: 8,
        },
        RegisterDef {
            name: "x5".into(),
            offset: 48,
            size: 8,
        },
        RegisterDef {
            name: "x8".into(),
            offset: 0,
            size: 8,
        },
        RegisterDef {
            name: "sp".into(),
            offset: 56,
            size: 8,
        },
        RegisterDef {
            name: "a0".into(),
            offset: 8,
            size: 8,
        },
        RegisterDef {
            name: "a1".into(),
            offset: 16,
            size: 8,
        },
        RegisterDef {
            name: "a2".into(),
            offset: 24,
            size: 8,
        },
        RegisterDef {
            name: "a3".into(),
            offset: 32,
            size: 8,
        },
        RegisterDef {
            name: "a4".into(),
            offset: 40,
            size: 8,
        },
        RegisterDef {
            name: "a5".into(),
            offset: 48,
            size: 8,
        },
        RegisterDef {
            name: "a7".into(),
            offset: 0,
            size: 8,
        },
        RegisterDef {
            name: "r0".into(),
            offset: 8,
            size: 4,
        },
        RegisterDef {
            name: "r1".into(),
            offset: 16,
            size: 4,
        },
        RegisterDef {
            name: "r2".into(),
            offset: 24,
            size: 4,
        },
        RegisterDef {
            name: "r3".into(),
            offset: 32,
            size: 4,
        },
        RegisterDef {
            name: "r4".into(),
            offset: 40,
            size: 4,
        },
        RegisterDef {
            name: "r5".into(),
            offset: 48,
            size: 4,
        },
        RegisterDef {
            name: "r7".into(),
            offset: 0,
            size: 4,
        },
        RegisterDef {
            name: "r13".into(),
            offset: 56,
            size: 4,
        },
        RegisterDef {
            name: "XMM0".into(),
            offset: 128,
            size: 16,
        },
        RegisterDef {
            name: "XMM1".into(),
            offset: 144,
            size: 16,
        },
        RegisterDef {
            name: "XMM2".into(),
            offset: 160,
            size: 16,
        },
    ];
    for i in 0..16u64 {
        defs.push(RegisterDef {
            name: format!("cr{i}"),
            offset: 256 + i * 4,
            size: 4,
        });
    }
    let addr_bytes: u8 = if matches!(arch, ArchId::Arm | ArchId::Thumb) {
        4
    } else {
        8
    };
    IsaInfo {
        language_id: format!("mock:{arch}"),
        arch,
        endian: Endianness::Little,
        addr_bits: u32::from(addr_bytes) * 8,
        spaces: vec![
            SpaceDef {
                id: RAM,
                name: "ram".into(),
                kind: AddressSpaceKind::Ram,
                addr_bytes,
                wordsize: 1,
                is_default: true,
                big_endian: false,
            },
            SpaceDef {
                id: CONST,
                name: "const".into(),
                kind: AddressSpaceKind::Constant,
                addr_bytes: 8,
                wordsize: 1,
                is_default: false,
                big_endian: false,
            },
            SpaceDef {
                id: REG,
                name: "register".into(),
                kind: AddressSpaceKind::Register,
                addr_bytes: 4,
                wordsize: 1,
                is_default: false,
                big_endian: false,
            },
            SpaceDef {
                id: UNIQUE,
                name: "unique".into(),
                kind: AddressSpaceKind::Unique,
                addr_bytes: 4,
                wordsize: 1,
                is_default: false,
                big_endian: false,
            },
        ],
        default_space: RAM,
        const_space: CONST,
        register_space: REG,
        unique_space: UNIQUE,
        registers: RegisterMap::new(REG, defs),
        context_fields: Vec::new(),
        user_ops,
        program_counter: Some("PC".into()),
        stack_pointer: Some("RSP".into()),
        default_context: ContextState::default(),
        noflow_mask: ContextState::default(),
        max_inst_len: 4,
        unique_base: 0,
        unique_mask: 0,
    }
}

struct TableDecoder {
    info: IsaInfo,
    program: BTreeMap<u64, Vec<PcodeInst>>,
}

impl Decoder for TableDecoder {
    fn isa_info(&self) -> &IsaInfo {
        &self.info
    }

    fn spec_digest(&self) -> [u8; 32] {
        [0x77; 32]
    }

    fn decode(
        &self,
        addr: Address,
        _bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        let ops = self.program.get(&addr.offset).cloned().unwrap_or_default();
        Ok(DecodedInst {
            addr,
            len: 1,
            mnemonic: "OP".into(),
            operands_text: String::new(),
            ops,
            next_context: ctx,
            context_commits: Vec::new(),
            delay_slot_bytes: 0,
        })
    }
}

#[test]
fn mte_lite_tag_check_and_snapshot() {
    let mut mmu = SoftMmu::new();
    let base = Address::new(RAM, 0x2000);
    mmu.map_range(base, 0x1000, PagePerm::RW | PagePerm::INIT)
        .unwrap();
    mmu.write_int(base, 0xdead_beef, 4, Endianness::Little)
        .unwrap();

    // Fast path works before enabling MTE.
    assert!(!mmu.mte_enabled());
    assert!(mmu.fast_page_read(RAM, 2).is_some());

    MteLite::set_enabled(&mut mmu, true);
    assert!(mmu.fast_page_read(RAM, 2).is_none());
    assert!(mmu.fast_page_write(RAM, 2).is_none());

    MteLite::set_granule_tag(&mut mmu, base, 32, 0x7);
    assert_eq!(MteLite::get_granule_tag(&mmu, base), 0x7);
    assert_eq!(
        MteLite::get_granule_tag(&mmu, Address::new(RAM, 0x2010)),
        0x7
    );
    assert_eq!(
        MteLite::get_granule_tag(&mmu, Address::new(RAM, 0x2020)),
        0x0
    );

    let good_ptr = Address::new(RAM, MteLite::tag_pointer(0x2000, 0x7));
    let bad_ptr = Address::new(RAM, MteLite::tag_pointer(0x2000, 0x3));
    assert_eq!(MteLite::ptr_tag(good_ptr.offset), 0x7);
    assert_eq!(MteLite::strip_tag(good_ptr.offset), 0x2000);
    assert_eq!(
        mmu.read_int(good_ptr, 4, Endianness::Little).unwrap(),
        0xdead_beef
    );

    assert_eq!(
        mmu.read_int(bad_ptr, 4, Endianness::Little),
        Err(MemAccessFault::Fault {
            addr: bad_ptr,
            kind: MemFaultKind::TagMismatch,
        })
    );
    assert_eq!(
        mmu.write_int(bad_ptr, 1, 4, Endianness::Little),
        Err(MemAccessFault::Fault {
            addr: bad_ptr,
            kind: MemFaultKind::TagMismatch,
        })
    );

    let snap = mmu.snapshot();
    MteLite::set_granule_tag(&mut mmu, base, 16, 0x2);
    assert_eq!(MteLite::get_granule_tag(&mmu, base), 0x2);
    mmu.restore(&snap);
    assert_eq!(MteLite::get_granule_tag(&mmu, base), 0x7);

    // Verify Emulator upgrades MemFaultKind::TagMismatch -> SanitizerKind::TagMismatch.
    let info = build_isa(ArchId::Aarch64, Vec::new());
    let mut load_op = pcode(
        PcodeOp::Load,
        Some(vn(REG, 0, 4)),
        vec![vn(CONST, 0, 8), vn(REG, 8, 8)],
    );
    load_op.target_space = Some(RAM);
    let mut prog = BTreeMap::new();
    prog.insert(0x1000, vec![load_op]);
    let mut emu = Emulator::new(
        Arc::new(TableDecoder {
            info,
            program: prog,
        }),
        EmulatorConfig::default(),
    );
    emu.mmu_mut()
        .map_range(
            Address::new(RAM, 0x1000),
            0x2000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .unwrap();
    MteLite::set_enabled(emu.mmu_mut(), true);
    MteLite::set_granule_tag(emu.mmu_mut(), base, 16, 0x9);
    emu.set_pc(Address::new(RAM, 0x1000));
    emu.set_reg("x0", u128::from(MteLite::tag_pointer(0x2000, 0x1)))
        .unwrap();
    let exit = emu.step_insn();
    assert!(matches!(
        exit,
        EmuExit::SanitizerTrap {
            kind: SanitizerKind::TagMismatch,
            ..
        }
    ));
}

struct MockPager {
    ro_data: Mutex<bool>,
}

impl VaTranslator for MockPager {
    fn is_enabled(&self) -> bool {
        true
    }

    fn translate(
        &self,
        _space: AddressSpaceId,
        vaddr: u64,
        access: VaAccess,
        _phys_read: &mut dyn FnMut(u64, &mut [u8]) -> Result<(), MemFaultKind>,
        _phys_write: &mut dyn FnMut(u64, &[u8]) -> Result<(), MemFaultKind>,
    ) -> Result<VaTranslation, MemFaultKind> {
        let page = vaddr & !0xfff;
        let off = vaddr & 0xfff;
        match page {
            0x1000_0000 => Ok(VaTranslation {
                paddr: 0x2000 | off,
                page_size: 4096,
                writable: true,
                executable: true,
            }),
            0x1000_1000 => {
                let ro = *self.ro_data.lock().unwrap();
                if ro && access == VaAccess::Write {
                    return Err(MemFaultKind::PermissionDenied);
                }
                Ok(VaTranslation {
                    paddr: 0x3000 | off,
                    page_size: 4096,
                    writable: !ro,
                    executable: false,
                })
            }
            _ => Err(MemFaultKind::Unmapped),
        }
    }
}

#[test]
fn softmmu_va_translator_fast_page_and_permissions() {
    let mut mmu = SoftMmu::new();
    mmu.map_range(
        Address::new(RAM, 0x2000),
        0x2000,
        PagePerm::RWX | PagePerm::INIT,
    )
    .unwrap();
    mmu.write_phys_raw(Address::new(RAM, 0x3000), &[0xaa, 0xbb, 0xcc, 0xdd])
        .unwrap();
    let pager = Arc::new(MockPager {
        ro_data: Mutex::new(true),
    });
    mmu.set_translator(Some(pager.clone()));
    assert!(mmu.paging_enabled());

    // RW page maps cleanly through fast_page_read & fast_page_write.
    assert!(mmu.fast_page_read(RAM, 0x1000_0000 >> 12).is_some());
    assert!(mmu.fast_page_write(RAM, 0x1000_0000 >> 12).is_some());
    // RO page allows fast_page_read, denies fast_page_write.
    assert!(mmu.fast_page_read(RAM, 0x1000_1000 >> 12).is_some());
    assert!(mmu.fast_page_write(RAM, 0x1000_1000 >> 12).is_none());

    assert_eq!(
        mmu.read_int(Address::new(RAM, 0x1000_1000), 4, Endianness::Little)
            .unwrap(),
        0xddcc_bbaa
    );
    assert_eq!(
        mmu.write_int(Address::new(RAM, 0x1000_1000), 1, 4, Endianness::Little),
        Err(MemAccessFault::Fault {
            addr: Address::new(RAM, 0x1000_1000),
            kind: MemFaultKind::PermissionDenied,
        })
    );

    let ep = mmu.tlb_epoch();
    *pager.ro_data.lock().unwrap() = false;
    mmu.flush_all_tlbs();
    assert!(mmu.tlb_epoch() > ep);
    mmu.write_int(
        Address::new(RAM, 0x1000_1000),
        0x1234_5678,
        4,
        Endianness::Little,
    )
    .unwrap();
    let mut raw = [0u8; 4];
    mmu.read_phys_raw(Address::new(RAM, 0x3000), &mut raw)
        .unwrap();
    assert_eq!(u32::from_le_bytes(raw), 0x1234_5678);
}

#[test]
fn linux_user_stat_sizes_poll_statx_hwprobe_and_auxv() {
    for (arch, sys_num, expected_size) in [
        (ArchId::X86_64, 5u64, 144usize),
        (ArchId::Aarch64, 80, 128),
        (ArchId::Riscv64, 80, 128),
        (ArchId::Arm, 108, 64),
        (ArchId::Arm, 197, 104),
    ] {
        let isa = build_isa(arch, vec![]);
        let mut cpu = gndli_emu::CpuState::new(&isa);
        let mut mmu = SoftMmu::new();
        mmu.map_range(
            Address::new(RAM, 0x10000),
            0x2000,
            PagePerm::RW | PagePerm::INIT,
        )
        .unwrap();
        let buf = 0x10100u64;
        mmu.write_bytes(Address::new(RAM, buf), &[0xa5; 200])
            .unwrap();
        let (num_reg, ret_reg, a0, a1) = match arch {
            ArchId::X86_64 => ("RAX", "RAX", "RDI", "RSI"),
            ArchId::Aarch64 => ("x8", "x0", "x0", "x1"),
            ArchId::Riscv64 => ("a7", "a0", "a0", "a1"),
            _ => ("r7", "r0", "r0", "r1"),
        };
        cpu.set_reg(&isa, num_reg, u128::from(sys_num)).unwrap();
        cpu.set_reg(&isa, a0, 1).unwrap();
        cpu.set_reg(&isa, a1, u128::from(buf)).unwrap();
        let mut env = LinuxUserEnv::new();
        let res = env
            .handle_syscall(
                &mut cpu,
                &mut mmu,
                &isa,
                Address::new(RAM, 0x1000),
                SyscallKind::Syscall,
                None,
            )
            .unwrap();
        assert_eq!(res, None);
        assert_eq!(cpu.get_reg(&isa, ret_reg).unwrap(), 0);
        let mut sentinel = [0u8; 1];
        mmu.read_bytes(Address::new(RAM, buf + expected_size as u64), &mut sentinel)
            .unwrap();
        assert_eq!(
            sentinel[0], 0xa5,
            "fstat overwrote canary for {arch} sys={sys_num}"
        );
    }

    // x86_64 poll + statx + newfstatat + auxv defaults.
    let isa = build_isa(ArchId::X86_64, vec![]);
    let mut cpu = gndli_emu::CpuState::new(&isa);
    let mut mmu = SoftMmu::new();
    mmu.map_range(
        Address::new(RAM, 0x10000),
        0x4000,
        PagePerm::RW | PagePerm::INIT,
    )
    .unwrap();
    let mut env = LinuxUserEnv::new();
    // poll([{fd:1, events:POLLOUT}, {fd:-1, events:POLLIN}, {fd:9, events:POLLIN}], 3, 0)
    let fds = 0x10000u64;
    let entries: &[(i32, u16)] = &[(1, 4), (-1, 1), (9, 1)];
    for (i, &(fd, ev)) in entries.iter().enumerate() {
        let off = fds + (i as u64) * 8;
        mmu.write_int(
            Address::new(RAM, off),
            u128::from(fd as u32),
            4,
            Endianness::Little,
        )
        .unwrap();
        mmu.write_int(
            Address::new(RAM, off + 4),
            u128::from(ev),
            2,
            Endianness::Little,
        )
        .unwrap();
    }
    cpu.set_reg(&isa, "RAX", 7).unwrap();
    cpu.set_reg(&isa, "RDI", u128::from(fds)).unwrap();
    cpu.set_reg(&isa, "RSI", 3).unwrap();
    cpu.set_reg(&isa, "RDX", 0).unwrap();
    env.handle_syscall(
        &mut cpu,
        &mut mmu,
        &isa,
        Address::new(RAM, 0),
        SyscallKind::Syscall,
        None,
    )
    .unwrap();
    assert_eq!(cpu.get_reg(&isa, "RAX").unwrap(), 2);
    assert_eq!(
        mmu.read_int(Address::new(RAM, fds + 6), 2, Endianness::Little)
            .unwrap(),
        4
    );
    assert_eq!(
        mmu.read_int(Address::new(RAM, fds + 14), 2, Endianness::Little)
            .unwrap(),
        0
    );
    assert_eq!(
        mmu.read_int(Address::new(RAM, fds + 22), 2, Endianness::Little)
            .unwrap(),
        0x20
    );

    // setup_initial_stack auxv checks.
    let sp = env
        .setup_initial_stack(
            &mut cpu,
            &mut mmu,
            &isa,
            0x13f00,
            &["/bin/test"],
            &[],
            &[
                (AT_PHDR, 0x40_0040),
                (AT_PHENT, 56),
                (AT_PHNUM, 4),
                (AT_ENTRY, 0x40_1000),
            ],
        )
        .unwrap();
    let mut keys = Vec::new();
    let mut cur = sp + 8 * 4; // skip argc, argv[0], NULL, NULL
    loop {
        let k = mmu
            .read_int(Address::new(RAM, cur), 8, Endianness::Little)
            .unwrap() as u64;
        cur += 16;
        if k == 0 {
            break;
        }
        keys.push(k);
    }
    for req in [
        AT_PHDR, AT_PHENT, AT_PHNUM, AT_ENTRY, AT_CLKTCK, AT_HWCAP, AT_SECURE, AT_EXECFN,
    ] {
        assert!(keys.contains(&req), "missing auxv key {req}");
    }

    // Synthetic ELF64 ET_DYN parse.
    let mut elf = vec![0u8; 256];
    elf[0..4].copy_from_slice(&[0x7f, b'E', b'L', b'F']);
    elf[4] = 2;
    elf[5] = 1;
    elf[16..18].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN
    elf[24..32].copy_from_slice(&0x1234u64.to_le_bytes());
    elf[32..40].copy_from_slice(&64u64.to_le_bytes());
    elf[54..56].copy_from_slice(&56u16.to_le_bytes());
    elf[56..58].copy_from_slice(&1u16.to_le_bytes());
    elf[64..68].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    elf[96..104].copy_from_slice(&256u64.to_le_bytes()); // p_filesz
    let parsed = ElfAuxvInfo::parse(&elf).unwrap();
    assert!(parsed.is_pie);
    assert_eq!(parsed.phdr_vaddr, 64);
    assert_eq!(parsed.entry, 0x1234);

    // mprotect(PROT_NONE) preserves MAP (faults with NoRead, not Unmapped).
    cpu.set_reg(&isa, "RAX", 10).unwrap();
    cpu.set_reg(&isa, "RDI", 0x11000).unwrap();
    cpu.set_reg(&isa, "RSI", 0x1000).unwrap();
    cpu.set_reg(&isa, "RDX", 0).unwrap();
    env.handle_syscall(
        &mut cpu,
        &mut mmu,
        &isa,
        Address::new(RAM, 0),
        SyscallKind::Syscall,
        None,
    )
    .unwrap();
    assert_eq!(cpu.get_reg(&isa, "RAX").unwrap(), 0);
    assert_eq!(
        mmu.read_int(Address::new(RAM, 0x11000), 4, Endianness::Little),
        Err(MemAccessFault::Fault {
            addr: Address::new(RAM, 0x11000),
            kind: MemFaultKind::NoRead,
        })
    );
    // newfstatat(1, "", statbuf, AT_EMPTY_PATH=0x1000) and statx(1, "", AT_EMPTY_PATH, 0x7ff, buf).
    mmu.write_bytes(Address::new(RAM, 0x10200), &[0u8]).unwrap();
    cpu.set_reg(&isa, "RAX", 262).unwrap();
    cpu.set_reg(&isa, "RDI", 1).unwrap();
    cpu.set_reg(&isa, "RSI", 0x10200).unwrap();
    cpu.set_reg(&isa, "RDX", 0x10300).unwrap();
    cpu.set_reg(&isa, "R10", 0x1000).unwrap();
    env.handle_syscall(
        &mut cpu,
        &mut mmu,
        &isa,
        Address::new(RAM, 0),
        SyscallKind::Syscall,
        None,
    )
    .unwrap();
    assert_eq!(cpu.get_reg(&isa, "RAX").unwrap(), 0);
    cpu.set_reg(&isa, "RAX", 332).unwrap();
    cpu.set_reg(&isa, "RDX", 0x1000).unwrap();
    cpu.set_reg(&isa, "R10", 0x7ff).unwrap();
    cpu.set_reg(&isa, "R8", 0x10400).unwrap();
    env.handle_syscall(
        &mut cpu,
        &mut mmu,
        &isa,
        Address::new(RAM, 0),
        SyscallKind::Syscall,
        None,
    )
    .unwrap();
    assert_eq!(cpu.get_reg(&isa, "RAX").unwrap(), 0);
    assert_eq!(
        mmu.read_int(Address::new(RAM, 0x10400 + 28), 2, Endianness::Little)
            .unwrap(),
        0o020_620
    );

    // ARM ugetrlimit (191).
    let arm_isa = build_isa(ArchId::Arm, vec![]);
    let mut arm_cpu = gndli_emu::CpuState::new(&arm_isa);
    arm_cpu.set_reg(&arm_isa, "r7", 191).unwrap();
    arm_cpu.set_reg(&arm_isa, "r0", 3).unwrap();
    arm_cpu.set_reg(&arm_isa, "r1", 0x10600).unwrap();
    env.handle_syscall(
        &mut arm_cpu,
        &mut mmu,
        &arm_isa,
        Address::new(RAM, 0),
        SyscallKind::ArmSwi(0),
        None,
    )
    .unwrap();
    assert_eq!(arm_cpu.get_reg(&arm_isa, "r0").unwrap(), 0);
    assert_eq!(
        mmu.read_int(Address::new(RAM, 0x10600), 4, Endianness::Little)
            .unwrap(),
        8 * 1024 * 1024
    );

    // riscv_hwprobe (258).
    let rv_isa = build_isa(ArchId::Riscv64, vec![]);
    let mut rv_cpu = gndli_emu::CpuState::new(&rv_isa);
    mmu.write_int(Address::new(RAM, 0x10500), 3, 8, Endianness::Little)
        .unwrap(); // BASE_BEHAVIOR
    mmu.write_int(Address::new(RAM, 0x10510), 999, 8, Endianness::Little)
        .unwrap();
    rv_cpu.set_reg(&rv_isa, "a7", 258).unwrap();
    rv_cpu.set_reg(&rv_isa, "a0", 0x10500).unwrap();
    rv_cpu.set_reg(&rv_isa, "a1", 2).unwrap();
    env.handle_syscall(
        &mut rv_cpu,
        &mut mmu,
        &rv_isa,
        Address::new(RAM, 0),
        SyscallKind::Ecall,
        None,
    )
    .unwrap();
    assert_eq!(rv_cpu.get_reg(&rv_isa, "a0").unwrap(), 0);
    assert_eq!(
        mmu.read_int(Address::new(RAM, 0x10508), 8, Endianness::Little)
            .unwrap(),
        1
    );
    assert_eq!(
        mmu.read_int(Address::new(RAM, 0x10510), 8, Endianness::Little)
            .unwrap(),
        u128::from(u64::MAX)
    );
}

#[test]
fn simd_neon_and_arm_coprocessor_userops() {
    let user_ops = vec![
        "pshuflw".into(),
        "NEON_umaxp".into(),
        "coprocessor_movefromRt".into(),
        "coprocessor_moveto".into(),
        "pmovmskb".into(),
    ];
    let info = build_isa(ArchId::Arm, user_ops);
    let xmm0 = info.registers.varnode_by_name("XMM0").unwrap();
    let xmm1 = info.registers.varnode_by_name("XMM1").unwrap();
    let xmm2 = info.registers.varnode_by_name("XMM2").unwrap();
    let r0 = info.registers.varnode_by_name("r0").unwrap();
    let r1 = info.registers.varnode_by_name("r1").unwrap();
    let cr13 = info.registers.varnode_by_name("cr13").unwrap();
    let cr0 = info.registers.varnode_by_name("cr0").unwrap();

    let call = |uid: u32, out: Option<Varnode>, mut args: Vec<Varnode>| {
        args.insert(0, vn(CONST, u64::from(uid), 4));
        PcodeInst {
            op: PcodeOp::CallOther,
            output: out,
            inputs: args,
            target_space: None,
            user_op: Some(UserOpId(uid)),
        }
    };

    let mut prog = BTreeMap::new();
    prog.insert(
        0x1000,
        vec![
            call(0, Some(xmm1), vec![xmm1, xmm0, vn(CONST, 0x1b, 8)]), // pshuflw reverse low 4 words
            call(1, Some(xmm2), vec![xmm0, xmm1, vn(CONST, 1, 1)]),    // NEON_umaxp 16B
            call(
                3,
                None,
                vec![
                    vn(CONST, 15, 4),
                    vn(CONST, 0, 4),
                    vn(CONST, 3, 4),
                    r1,
                    cr13,
                    cr0,
                ],
            ),
            call(
                2,
                Some(r0),
                vec![
                    vn(CONST, 15, 4),
                    vn(CONST, 0, 4),
                    vn(CONST, 3, 4),
                    cr13,
                    cr0,
                ],
            ),
            call(4, Some(r1), vec![xmm0]),
        ],
    );
    let mut emu = Emulator::new(
        Arc::new(TableDecoder {
            info,
            program: prog,
        }),
        EmulatorConfig::default(),
    );
    emu.mmu_mut()
        .map_range(
            Address::new(RAM, 0x1000),
            0x1000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .unwrap();
    emu.set_reg("XMM0", 0x8000_0000_0000_0000_0004_0003_0002_0001u128)
        .unwrap();
    emu.set_reg("r1", 0x1234_5678).unwrap();
    emu.set_pc(Address::new(RAM, 0x1000));
    assert_eq!(emu.step_insn(), EmuExit::StepLimit);
    assert_eq!(
        emu.get_reg("XMM1").unwrap(),
        0x8000_0000_0000_0000_0001_0002_0003_0004u128
    );
    assert_eq!(emu.get_reg("r0").unwrap(), 0x1234_5678);
    assert_eq!(emu.get_reg("r1").unwrap(), 0x8000);
}

#[test]
fn mark_code_range_translates_va_to_pa_when_paging_enabled() {
    let mut mmu = SoftMmu::new();
    // Map backing physical page 0x2000 (where MockPager maps VA 0x1000_0000) and a decoy
    // physical page at 0x1000_0000 (must NOT receive IN_CODE_CACHE).
    mmu.map_range(
        Address::new(RAM, 0x2000),
        0x1000,
        PagePerm::RWX | PagePerm::INIT,
    )
    .unwrap();
    mmu.map_range(
        Address::new(RAM, 0x1000_0000),
        0x1000,
        PagePerm::RWX | PagePerm::INIT,
    )
    .unwrap();
    mmu.set_translator(Some(Arc::new(MockPager {
        ro_data: Mutex::new(false),
    })));
    assert!(mmu.paging_enabled());

    mmu.mark_code_range(Address::new(RAM, 0x1000_0000), 4)
        .unwrap();
    // Writing through the translated VA must observe IN_CODE_CACHE on PA 0x2000.
    assert!(mmu.fast_page_write(RAM, 0x1000_0000 >> 12).is_none());
    mmu.write_bytes(Address::new(RAM, 0x1000_0000), &[0x90])
        .unwrap();
    assert_eq!(mmu.smc_event_count(), 1);
    let _drained = mmu.drain_smc_events();

    // Disabling paging reveals PA 0x2000 carries IN_CODE_CACHE while decoy PA 0x1000_0000 does not.
    mmu.set_paging_enabled(false);
    assert!(mmu.fast_page_write(RAM, 0x2000 >> 12).is_none());
    assert!(mmu.fast_page_write(RAM, 0x1000_0000 >> 12).is_some());
}

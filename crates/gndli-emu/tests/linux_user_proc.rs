//! Regression tests for `LinuxUserEnv` `fork`/`execve`/`pipe`/`wait4` and `CPUID` scratch safety.

#![cfg(not(target_arch = "wasm32"))]

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness, Varnode};
use gndli_emu::{
    CpuState, DefaultUserOpHandler, FidelityTracker, LinuxUserEnv, PagePerm, SoftMmu,
    SyscallHandler, SyscallKind, UserOpContext, UserOpHandler, UserOpOutcome, Value,
};
use gndli_sleigh::{ContextState, IsaInfo, RegisterDef, RegisterMap, SpaceDef, UserOpId};

const RAM: AddressSpaceId = AddressSpaceId(0);
const REG: AddressSpaceId = AddressSpaceId(1);
const CONST: AddressSpaceId = AddressSpaceId(2);
const UNIQ: AddressSpaceId = AddressSpaceId(3);

fn x64_isa() -> IsaInfo {
    let regs = RegisterMap::new(
        REG,
        [
            ("RAX", 0),
            ("RBX", 8),
            ("RCX", 16),
            ("RDX", 24),
            ("RSP", 32),
            ("RSI", 40),
            ("RDI", 48),
            ("R8", 64),
            ("R9", 72),
            ("R10", 80),
            ("RIP", 96),
            ("EAX", 0),
            ("ECX", 16),
        ]
        .into_iter()
        .map(|(n, o)| RegisterDef {
            name: n.to_string(),
            offset: o,
            size: if n.starts_with('E') { 4 } else { 8 },
        })
        .collect(),
    );
    IsaInfo {
        language_id: "x86:LE:64:default".to_string(),
        arch: ArchId::X86_64,
        endian: Endianness::Little,
        addr_bits: 64,
        max_inst_len: 15,
        default_space: RAM,
        register_space: REG,
        const_space: CONST,
        unique_space: UNIQ,
        unique_base: 0x100,
        unique_mask: 0xFFFF_FFFF,
        spaces: vec![
            SpaceDef {
                id: RAM,
                name: "ram".to_string(),
                kind: AddressSpaceKind::Ram,
                addr_bytes: 8,
                wordsize: 1,
                big_endian: false,
                is_default: true,
            },
            SpaceDef {
                id: REG,
                name: "register".to_string(),
                kind: AddressSpaceKind::Register,
                addr_bytes: 4,
                wordsize: 1,
                big_endian: false,
                is_default: false,
            },
            SpaceDef {
                id: CONST,
                name: "const".to_string(),
                kind: AddressSpaceKind::Constant,
                addr_bytes: 8,
                wordsize: 1,
                big_endian: false,
                is_default: false,
            },
            SpaceDef {
                id: UNIQ,
                name: "unique".to_string(),
                kind: AddressSpaceKind::Unique,
                addr_bytes: 4,
                wordsize: 1,
                big_endian: false,
                is_default: false,
            },
        ],
        registers: regs,
        program_counter: Some("RIP".to_string()),
        stack_pointer: Some("RSP".to_string()),
        context_fields: Vec::new(),
        default_context: ContextState::ZERO,
        noflow_mask: ContextState::ZERO,
        user_ops: Vec::new(),
    }
}

fn sys(
    env: &mut LinuxUserEnv,
    cpu: &mut CpuState,
    mmu: &mut SoftMmu,
    isa: &IsaInfo,
    nr: u64,
    args: [u64; 3],
) -> (Option<i32>, i64) {
    cpu.set_reg(isa, "RAX", u128::from(nr)).expect("nr");
    cpu.set_reg(isa, "RDI", u128::from(args[0])).expect("a0");
    cpu.set_reg(isa, "RSI", u128::from(args[1])).expect("a1");
    cpu.set_reg(isa, "RDX", u128::from(args[2])).expect("a2");
    cpu.pc = Address::new(RAM, 0x1000);
    let ex = env
        .handle_syscall(cpu, mmu, isa, cpu.pc, SyscallKind::Syscall, None)
        .expect("syscall");
    let ret = cpu.get_reg(isa, "RAX").expect("ret") as i64;
    (ex, ret)
}

fn make_elf64(phdrs: &[(u32, u64, u64, u64, u64)], payload: &[u8], entry: u64) -> Vec<u8> {
    let mut buf = vec![0u8; 64 + phdrs.len() * 56];
    buf[0..4].copy_from_slice(&[0x7f, b'E', b'L', b'F']);
    buf[4] = 2; // ELF64
    buf[5] = 1; // LE
    buf[6] = 1;
    buf[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    buf[18..20].copy_from_slice(&62u16.to_le_bytes()); // EM_X86_64
    buf[24..32].copy_from_slice(&entry.to_le_bytes());
    buf[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
    buf[54..56].copy_from_slice(&56u16.to_le_bytes());
    buf[56..58].copy_from_slice(&(phdrs.len() as u16).to_le_bytes());
    for (i, &(flags, off, vaddr, filesz, memsz)) in phdrs.iter().enumerate() {
        let p = 64 + i * 56;
        buf[p..p + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
        buf[p + 4..p + 8].copy_from_slice(&flags.to_le_bytes());
        buf[p + 8..p + 16].copy_from_slice(&off.to_le_bytes());
        buf[p + 16..p + 24].copy_from_slice(&vaddr.to_le_bytes());
        buf[p + 32..p + 40].copy_from_slice(&filesz.to_le_bytes());
        buf[p + 40..p + 48].copy_from_slice(&memsz.to_le_bytes());
    }
    buf.extend_from_slice(payload);
    buf
}

#[test]
fn pipe_efault_preserves_bytes_and_execve_validates_and_unions_shared_pages() {
    let isa = x64_isa();
    let mut cpu = CpuState::new(&isa);
    let mut mmu = SoftMmu::new();
    mmu.map_range(
        Address::new(RAM, 0x2000),
        0x2000,
        PagePerm::RW | PagePerm::INIT,
    )
    .expect("map");
    let mut env = LinuxUserEnv::new();

    // pipe(&fds) -> write "hi" -> read to unmapped addr (EFAULT) -> read to valid addr gets "hi".
    assert_eq!(
        sys(&mut env, &mut cpu, &mut mmu, &isa, 22, [0x2000, 0, 0]),
        (None, 0)
    );
    let rfd = mmu
        .read_int(Address::new(RAM, 0x2000), 4, Endianness::Little)
        .expect("rfd") as u64;
    let wfd = mmu
        .read_int(Address::new(RAM, 0x2004), 4, Endianness::Little)
        .expect("wfd") as u64;
    mmu.write_bytes(Address::new(RAM, 0x2010), b"hi")
        .expect("msg");
    assert_eq!(
        sys(&mut env, &mut cpu, &mut mmu, &isa, 1, [wfd, 0x2010, 2]),
        (None, 2)
    );
    assert_eq!(
        sys(&mut env, &mut cpu, &mut mmu, &isa, 0, [rfd, 0xdead_0000, 2]),
        (None, -14)
    );
    assert_eq!(
        sys(&mut env, &mut cpu, &mut mmu, &isa, 0, [rfd, 0x2020, 2]),
        (None, 2)
    );
    let mut got = [0u8; 2];
    mmu.read_bytes(Address::new(RAM, 0x2020), &mut got)
        .expect("rd");
    assert_eq!(&got, b"hi");

    // Unregistered execve fails closed with ENOENT (-2) without clearing RAM.
    mmu.write_bytes(Address::new(RAM, 0x2100), b"/nope\0")
        .expect("path");
    assert_eq!(
        sys(&mut env, &mut cpu, &mut mmu, &isa, 59, [0x2100, 0, 0]),
        (None, -2)
    );

    // Malformed ELF with p_filesz > p_memsz fails with ENOEXEC (-8) and preserves caller RAM.
    let bad_elf = make_elf64(&[(5, 120, 0x400000, 4, 2)], b"ABCD", 0x400000);
    env.register_exec_image("/bad", bad_elf);
    mmu.write_bytes(Address::new(RAM, 0x2100), b"/bad\0")
        .expect("path");
    assert_eq!(
        sys(&mut env, &mut cpu, &mut mmu, &isa, 59, [0x2100, 0, 0]),
        (None, -8)
    );
    assert_eq!(
        mmu.read_int(Address::new(RAM, 0x2010), 2, Endianness::Little)
            .expect("alive"),
        u128::from_le_bytes(*b"hi\0\0\0\0\0\0\0\0\0\0\0\0\0\0")
    );

    // Oversized p_memsz (> 256 MiB cap) fails with ENOMEM (-12) and preserves caller RAM.
    let huge_elf = make_elf64(&[(6, 120, 0x400000, 0, 512 * 1024 * 1024)], b"", 0x400000);
    env.register_exec_image("/huge", huge_elf);
    mmu.write_bytes(Address::new(RAM, 0x2100), b"/huge\0")
        .expect("path");
    assert_eq!(
        sys(&mut env, &mut cpu, &mut mmu, &isa, 59, [0x2100, 0, 0]),
        (None, -12)
    );

    // Shared 4 KiB page across two PT_LOAD segments (RX at 0x401000, RW at 0x401100): both bytes survive.
    let off = (64 + 2 * 56) as u64;
    let shared_elf = make_elf64(
        &[(5, off, 0x401000, 4, 4), (6, off + 4, 0x401100, 4, 4)],
        b"TEXTDATA",
        0x401000,
    );
    env.register_exec_image("/shared", shared_elf);
    mmu.write_bytes(Address::new(RAM, 0x2100), b"/shared\0")
        .expect("path");
    assert_eq!(
        sys(&mut env, &mut cpu, &mut mmu, &isa, 59, [0x2100, 0, 0]).0,
        None
    );
    let mut b1 = [0u8; 4];
    let mut b2 = [0u8; 4];
    mmu.read_bytes(Address::new(RAM, 0x401000), &mut b1)
        .expect("b1");
    mmu.read_bytes(Address::new(RAM, 0x401100), &mut b2)
        .expect("b2");
    assert_eq!(&b1, b"TEXT");
    assert_eq!(&b2, b"DATA");
}

#[test]
fn cpuid_scratch_page_skips_guest_mapped_page() {
    let isa = x64_isa();
    let mut cpu = CpuState::new(&isa);
    let mut mmu = SoftMmu::new();
    let guest_page = 0x0000_7fff_fffe_0000u64;
    mmu.map_range(
        Address::new(RAM, guest_page),
        0x1000,
        PagePerm::RW | PagePerm::INIT,
    )
    .expect("map");
    mmu.write_bytes(Address::new(RAM, guest_page), b"KEEP_GUEST_BYTES")
        .expect("seed");
    let mut fid = FidelityTracker::default();
    let mut h = DefaultUserOpHandler;
    let mut ctx = UserOpContext {
        cpu: &mut cpu,
        mmu: &mut mmu,
        isa: &isa,
        addr: Address::new(RAM, 0x1000),
        next_addr: Address::new(RAM, 0x1002),
        syscalls: None,
        nondet: None,
        fidelity: &mut fid,
        arg_varnodes: &[Varnode {
            space: CONST,
            offset: 0,
            size: 4,
        }],
    };
    let out = h
        .handle(
            UserOpId(1),
            "cpuid_basic_info",
            &[Value::from_u64(0, 4)],
            Some(8),
            &mut ctx,
        )
        .expect("cpuid");
    let UserOpOutcome::Continue(Some(ptr_val)) = out else {
        panic!("expected pointer value");
    };
    assert_ne!(ptr_val.as_u64(), guest_page);
    let mut check = [0u8; 16];
    mmu.read_bytes(Address::new(RAM, guest_page), &mut check)
        .expect("rd");
    assert_eq!(&check, b"KEEP_GUEST_BYTES");
}

#[test]
fn cpuid_leaf0_reports_authentic_amd_and_baseline_leaf1() {
    let isa = x64_isa();
    let mut cpu = CpuState::new(&isa);
    let mut mmu = SoftMmu::new();
    let mut fid = FidelityTracker::default();
    let mut h = DefaultUserOpHandler;
    let mut ctx = UserOpContext {
        cpu: &mut cpu,
        mmu: &mut mmu,
        isa: &isa,
        addr: Address::new(RAM, 0x1000),
        next_addr: Address::new(RAM, 0x1002),
        syscalls: None,
        nondet: None,
        fidelity: &mut fid,
        arg_varnodes: &[Varnode {
            space: CONST,
            offset: 0,
            size: 4,
        }],
    };
    let UserOpOutcome::Continue(Some(leaf0_ptr)) = h
        .handle(
            UserOpId(1),
            "cpuid_basic_info",
            &[Value::from_u64(0, 4)],
            Some(8),
            &mut ctx,
        )
        .expect("cpuid leaf 0")
    else {
        panic!("expected pointer value");
    };
    let mut leaf0 = [0u8; 16];
    ctx.mmu
        .read_bytes(Address::new(RAM, leaf0_ptr.as_u64()), &mut leaf0)
        .expect("read leaf 0");
    let max_leaf = u32::from_le_bytes([leaf0[0], leaf0[1], leaf0[2], leaf0[3]]);
    assert!(max_leaf >= 7, "max_leaf={max_leaf}");
    assert_eq!(&leaf0[4..16], b"AuthenticAMD");

    let UserOpOutcome::Continue(Some(leaf1_ptr)) = h
        .handle(
            UserOpId(2),
            "cpuid_Version_info",
            &[Value::from_u64(1, 4)],
            Some(8),
            &mut ctx,
        )
        .expect("cpuid leaf 1")
    else {
        panic!("expected pointer value");
    };
    let mut leaf1 = [0u8; 16];
    ctx.mmu
        .read_bytes(Address::new(RAM, leaf1_ptr.as_u64()), &mut leaf1)
        .expect("read leaf 1");
    let edx = u32::from_le_bytes([leaf1[8], leaf1[9], leaf1[10], leaf1[11]]);
    let sse2_fxsr_cmov = (1u32 << 0) | (1 << 15) | (1 << 24) | (1 << 25) | (1 << 26);
    assert_eq!(edx & sse2_fxsr_cmov, sse2_fxsr_cmov, "edx={edx:#x}");
}

fn x64_sse_isa() -> IsaInfo {
    let mut isa = x64_isa();
    let mut defs: Vec<RegisterDef> = isa.registers.all().to_vec();
    defs.push(RegisterDef {
        name: "FPUControlWord".to_string(),
        offset: 0x200,
        size: 2,
    });
    defs.push(RegisterDef {
        name: "FPUStatusWord".to_string(),
        offset: 0x202,
        size: 2,
    });
    defs.push(RegisterDef {
        name: "MXCSR".to_string(),
        offset: 0x204,
        size: 4,
    });
    for i in 0u64..16 {
        defs.push(RegisterDef {
            name: format!("XMM{i}"),
            offset: 0x300 + i * 16,
            size: 16,
        });
    }
    isa.registers = RegisterMap::new(REG, defs);
    isa
}

#[test]
fn fxsave_and_fxrstor_roundtrip_state_and_defaults() {
    let isa = x64_sse_isa();
    let mut cpu = CpuState::new(&isa);
    let mut mmu = SoftMmu::new();
    let buf_addr = 0x2000u64;
    mmu.map_range(Address::new(RAM, buf_addr), 0x1000, PagePerm::RW)
        .expect("map");
    for i in 0u8..16 {
        let name = format!("XMM{i}");
        let vn = isa.registers.varnode_by_name(&name).expect("xmm");
        let mut val = Value::zero(16);
        for (b, slot) in val.as_le_bytes_mut().iter_mut().enumerate() {
            *slot = i.wrapping_mul(0x11).wrapping_add(b as u8);
        }
        cpu.write_varnode(vn, &val).expect("write xmm");
    }
    let mut fid = FidelityTracker::default();
    let mut h = DefaultUserOpHandler;
    let mut ctx = UserOpContext {
        cpu: &mut cpu,
        mmu: &mut mmu,
        isa: &isa,
        addr: Address::new(RAM, 0x1000),
        next_addr: Address::new(RAM, 0x1003),
        syscalls: None,
        nondet: None,
        fidelity: &mut fid,
        arg_varnodes: &[Varnode {
            space: CONST,
            offset: buf_addr,
            size: 8,
        }],
    };
    let save_res = h
        .handle(
            UserOpId(10),
            "_fxsave",
            &[Value::from_u64(buf_addr, 8)],
            None,
            &mut ctx,
        )
        .expect("fxsave");
    assert_eq!(save_res, UserOpOutcome::Continue(None));
    let mut area = [0u8; 512];
    ctx.mmu
        .read_bytes(Address::new(RAM, buf_addr), &mut area)
        .expect("read area");
    assert_eq!(u16::from_le_bytes([area[0], area[1]]), 0x037f);
    assert_eq!(
        u32::from_le_bytes([area[24], area[25], area[26], area[27]]),
        0x1f80
    );
    assert_eq!(
        u32::from_le_bytes([area[28], area[29], area[30], area[31]]),
        0x0000_ffbf
    );

    // Clobber XMM0..15 + FCW/MXCSR, then restore with `_fxrstor64`.
    ctx.cpu.set_reg(ctx.isa, "FPUControlWord", 0x027f).unwrap();
    ctx.cpu.set_reg(ctx.isa, "MXCSR", 0x9fc0).unwrap();
    for i in 0u8..16 {
        let name = format!("XMM{i}");
        let vn = ctx.isa.registers.varnode_by_name(&name).expect("xmm");
        ctx.cpu.write_varnode(vn, &Value::zero(16)).unwrap();
    }
    let rst_res = h
        .handle(
            UserOpId(11),
            "_fxrstor64",
            &[Value::from_u64(buf_addr, 8)],
            None,
            &mut ctx,
        )
        .expect("fxrstor64");
    assert_eq!(rst_res, UserOpOutcome::Continue(None));
    assert_eq!(ctx.cpu.get_reg(ctx.isa, "FPUControlWord").unwrap(), 0x037f);
    assert_eq!(ctx.cpu.get_reg(ctx.isa, "MXCSR").unwrap(), 0x1f80);
    for i in 0u8..16 {
        let name = format!("XMM{i}");
        let vn = ctx.isa.registers.varnode_by_name(&name).expect("xmm");
        let got = ctx.cpu.read_varnode(vn).expect("read xmm");
        let expected: Vec<u8> = (0u8..16)
            .map(|b| i.wrapping_mul(0x11).wrapping_add(b))
            .collect();
        assert_eq!(got.as_le_bytes(), expected.as_slice(), "{name}");
    }
}

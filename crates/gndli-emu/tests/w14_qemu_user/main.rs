// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-14 `qemu-user` engine tests: `PT_INTERP` loading and `auxv`, confined `--sysroot`
//! host filesystem (`..`/symlink escape rejection), extra Linux ABI dispatch (i386, MIPS
//! O32/N64, PPC64, LoongArch64), streaming stdio, and a live dynamically linked `x86_64`
//! glibc program executed through its real `ld.so`.

#![cfg(not(target_arch = "wasm32"))]
#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use gndli_core::{Address, AddressSpaceId, AddressSpaceKind, ArchId, Endianness};
use gndli_emu::{
    AT_BASE, AT_EGID, AT_ENTRY, AT_EUID, AT_EXECFN, AT_FLAGS, AT_GID, AT_NULL, AT_PAGESZ, AT_PHDR,
    AT_PHENT, AT_PHNUM, AT_RANDOM, AT_SECURE, AT_UID, AuxvPair, CpuState, DEFAULT_BRK_BASE,
    DEFAULT_MMAP_BASE, DEFAULT_STACK_TOP, DefaultUserOpHandler, ElfAuxvInfo, ElfExecRequest,
    ElfLoadError, EmuExit, Emulator, GuestOutputSink, HostFsMode, HostFsPolicy, LinuxUserConfig,
    LinuxUserConfigError, LinuxUserEnv, NondetSource, PagePerm, SoftMmu, SyscallHandler,
    SyscallKind, UserOpContext, UserOpHandler, UserOpOutcome, Value,
};
use gndli_sleigh::{
    CompiledIsa, ContextState, IsaInfo, RegisterDef, RegisterMap, SpaceDef, UserOpId,
};

mod ext_abi;
mod hardening;
mod live;
mod sysroot;

const RAM: AddressSpaceId = AddressSpaceId(0);
const REG: AddressSpaceId = AddressSpaceId(1);
const CONST: AddressSpaceId = AddressSpaceId(2);
const UNIQ: AddressSpaceId = AddressSpaceId(3);
const ENOENT: i64 = -2;
const EACCES: i64 = -13;
const EROFS: i64 = -30;
const SCRATCH: u64 = 0x10_0000;
const SCRATCH_LEN: u64 = 0x1_0000;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Self-deleting temporary directory.
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("gndli-w14-qemu-{tag}-{}-{n}", std::process::id()));
        if dir.exists() {
            std::fs::remove_dir_all(&dir).expect("remove stale temp dir");
        }
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if let Err(err) = std::fs::remove_dir_all(&self.0) {
            assert!(
                err.kind() == std::io::ErrorKind::NotFound,
                "temp dir cleanup failed: {err}"
            );
        }
    }
}

struct MockIsa<'a> {
    lang: &'a str,
    arch: ArchId,
    endian: Endianness,
    addr_bits: u32,
    regs: &'a [(&'a str, u64, u32)],
    pc: &'a str,
    sp: &'a str,
}

fn mock_isa(spec: &MockIsa<'_>) -> IsaInfo {
    let regs = RegisterMap::new(
        REG,
        spec.regs
            .iter()
            .map(|&(name, offset, size)| RegisterDef {
                name: name.to_string(),
                offset,
                size,
            })
            .collect(),
    );
    let be = spec.endian == Endianness::Big;
    let space = |id, name: &str, kind, addr_bytes, is_default| SpaceDef {
        id,
        name: name.to_string(),
        kind,
        addr_bytes,
        wordsize: 1,
        big_endian: be,
        is_default,
    };
    IsaInfo {
        language_id: spec.lang.to_string(),
        arch: spec.arch,
        endian: spec.endian,
        addr_bits: spec.addr_bits,
        max_inst_len: 16,
        default_space: RAM,
        register_space: REG,
        const_space: CONST,
        unique_space: UNIQ,
        unique_base: 0x100,
        unique_mask: 0xFFFF_FFFF,
        spaces: vec![
            space(RAM, "ram", AddressSpaceKind::Ram, 8, true),
            space(REG, "register", AddressSpaceKind::Register, 4, false),
            space(CONST, "const", AddressSpaceKind::Constant, 8, false),
            space(UNIQ, "unique", AddressSpaceKind::Unique, 4, false),
        ],
        registers: regs,
        program_counter: Some(spec.pc.to_string()),
        stack_pointer: Some(spec.sp.to_string()),
        context_fields: Vec::new(),
        default_context: ContextState::ZERO,
        noflow_mask: ContextState::ZERO,
        user_ops: Vec::new(),
    }
}

fn x64_isa() -> IsaInfo {
    mock_isa(&MockIsa {
        lang: "x86:LE:64:default",
        arch: ArchId::X86_64,
        endian: Endianness::Little,
        addr_bits: 64,
        regs: &[
            ("RAX", 0, 8),
            ("RBX", 8, 8),
            ("RCX", 16, 8),
            ("RDX", 24, 8),
            ("RSP", 32, 8),
            ("RSI", 40, 8),
            ("RDI", 48, 8),
            ("R8", 64, 8),
            ("R9", 72, 8),
            ("R10", 80, 8),
            ("RIP", 96, 8),
            ("FS_OFFSET", 104, 8),
        ],
        pc: "RIP",
        sp: "RSP",
    })
}

/// Syscall-number, argument, and return register names of one mock ABI.
struct SysRegs<'a> {
    num: &'a str,
    args: &'a [&'a str],
    ret: &'a str,
}

/// Issue one syscall on a mock ISA by setting `num`/`args` registers and reading `ret`.
fn syscall(
    env: &mut LinuxUserEnv,
    cpu: &mut CpuState,
    mmu: &mut SoftMmu,
    isa: &IsaInfo,
    regs: &SysRegs<'_>,
    nr: u64,
    args: &[u64],
) -> i64 {
    cpu.set_reg(isa, regs.num, u128::from(nr)).expect("num reg");
    for (name, &val) in regs.args.iter().zip(args) {
        cpu.set_reg(isa, name, u128::from(val)).expect("arg reg");
    }
    cpu.pc = Address::new(RAM, 0x1000);
    let exit = env
        .handle_syscall(cpu, mmu, isa, cpu.pc, SyscallKind::Syscall, None)
        .expect("syscall");
    assert_eq!(exit, None, "syscall must not terminate the guest");
    let raw = cpu.get_reg(isa, regs.ret).expect("ret reg") as u64;
    if isa.addr_bits <= 32 {
        i64::from(raw as u32 as i32)
    } else {
        raw as i64
    }
}

const X64: SysRegs<'static> = SysRegs {
    num: "RAX",
    args: &["RDI", "RSI", "RDX", "R10", "R8", "R9"],
    ret: "RAX",
};

fn scratch_mmu() -> SoftMmu {
    let mut mmu = SoftMmu::new();
    mmu.map_range(
        Address::new(RAM, SCRATCH),
        SCRATCH_LEN,
        PagePerm::RW | PagePerm::INIT,
    )
    .expect("map scratch");
    mmu
}

fn put_cstr(mmu: &mut SoftMmu, addr: u64, s: &str) -> u64 {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    mmu.write_bytes(Address::new(RAM, addr), &bytes)
        .expect("write cstr");
    addr
}

fn read_mem(mmu: &mut SoftMmu, addr: u64, len: usize) -> Vec<u8> {
    let mut buf = vec![0u8; len];
    mmu.read_bytes(Address::new(RAM, addr), &mut buf)
        .expect("read mem");
    buf
}

// Shared x86_64 syscall numbers, flags, and scratch layout.
const NR_READ: u64 = 0;
const NR_WRITE: u64 = 1;
const NR_CLOSE: u64 = 3;
const NR_FSTAT: u64 = 5;
const NR_LSEEK: u64 = 8;
const NR_MMAP: u64 = 9;
const NR_PREAD64: u64 = 17;
const NR_GETDENTS64: u64 = 217;
const NR_OPENAT: u64 = 257;
const NR_NEWFSTATAT: u64 = 262;
const NR_READLINKAT: u64 = 267;
const NR_FACCESSAT: u64 = 269;
const AT_FDCWD: u64 = (-100i64) as u64;
const O_RDONLY: u64 = 0;
const O_WRONLY: u64 = 1;
const O_CREAT: u64 = 0x40;
const O_TRUNC: u64 = 0x200;
const O_DIRECTORY: u64 = 0x1_0000;
const R_OK: u64 = 4;
const W_OK: u64 = 2;
const PROT_READ: u64 = 1;
const MAP_PRIVATE: u64 = 2;
const X64_STAT_MODE_OFF: u64 = 24;
const X64_STAT_SIZE_OFF: u64 = 48;
const S_IFMT: u64 = 0o170_000;
const S_IFDIR: u64 = 0o040_000;
const S_IFREG: u64 = 0o100_000;
const PATH_BUF: u64 = SCRATCH;
const DATA_BUF: u64 = SCRATCH + 0x1000;
const STAT_BUF: u64 = SCRATCH + 0x3000;
const SECRET: &[u8] = b"TOPSECRET-OUTSIDE-SYSROOT";

fn mmu_put(mmu: &mut SoftMmu, addr: u64, data: &[u8]) {
    mmu.write_bytes(Address::new(RAM, addr), data)
        .expect("write data");
}

/// Live sink recording every streamed guest write.
struct RecordingSink(Arc<Mutex<Vec<u8>>>);

impl GuestOutputSink for RecordingSink {
    fn on_guest_output(&mut self, _fd: i32, data: &[u8]) {
        self.0.lock().expect("sink lock").extend_from_slice(data);
    }
}

// ---------------------------------------------------------------------------------------------
// (a) PT_INTERP + auxv
// ---------------------------------------------------------------------------------------------

const PT_LOAD: u32 = 1;
const PT_INTERP: u32 = 3;
const PT_PHDR: u32 = 6;
const EHDR64: usize = 64;
const PHDR64: usize = 56;

struct Phdr {
    p_type: u32,
    flags: u32,
    off: u64,
    vaddr: u64,
    filesz: u64,
    memsz: u64,
}

/// ELF64 header fields varied by the tests.
struct ElfSpec {
    e_type: u16,
    machine: u16,
    big_endian: bool,
    flags: u32,
    entry: u64,
}

/// `EM_X86_64`.
const EM_X86_64: u16 = 62;

/// Build an ELF64 image with the given header fields, program headers, and payload appended
/// after the header table.
fn make_elf64_for(spec: &ElfSpec, phdrs: &[Phdr], payload: &[u8]) -> Vec<u8> {
    let be = spec.big_endian;
    let w16 = |v: u16| if be { v.to_be_bytes() } else { v.to_le_bytes() };
    let w32 = |v: u32| if be { v.to_be_bytes() } else { v.to_le_bytes() };
    let w64 = |v: u64| if be { v.to_be_bytes() } else { v.to_le_bytes() };
    let mut buf = vec![0u8; EHDR64 + phdrs.len() * PHDR64];
    buf[0..4].copy_from_slice(&[0x7f, b'E', b'L', b'F']);
    buf[4] = 2;
    buf[5] = if be { 2 } else { 1 };
    buf[6] = 1;
    buf[16..18].copy_from_slice(&w16(spec.e_type));
    buf[18..20].copy_from_slice(&w16(spec.machine));
    buf[24..32].copy_from_slice(&w64(spec.entry));
    buf[32..40].copy_from_slice(&w64(EHDR64 as u64));
    buf[48..52].copy_from_slice(&w32(spec.flags));
    buf[54..56].copy_from_slice(&w16(PHDR64 as u16));
    buf[56..58].copy_from_slice(&w16(phdrs.len() as u16));
    for (i, ph) in phdrs.iter().enumerate() {
        let p = EHDR64 + i * PHDR64;
        buf[p..p + 4].copy_from_slice(&w32(ph.p_type));
        buf[p + 4..p + 8].copy_from_slice(&w32(ph.flags));
        buf[p + 8..p + 16].copy_from_slice(&w64(ph.off));
        buf[p + 16..p + 24].copy_from_slice(&w64(ph.vaddr));
        buf[p + 32..p + 40].copy_from_slice(&w64(ph.filesz));
        buf[p + 40..p + 48].copy_from_slice(&w64(ph.memsz));
    }
    buf.extend_from_slice(payload);
    buf
}

/// Build a little-endian `x86_64` ELF64 image.
fn make_elf64(e_type: u16, phdrs: &[Phdr], payload: &[u8], entry: u64) -> Vec<u8> {
    make_elf64_for(
        &ElfSpec {
            e_type,
            machine: EM_X86_64,
            big_endian: false,
            flags: 0,
            entry,
        },
        phdrs,
        payload,
    )
}

const INTERP_PATH: &str = "/lib64/ld-gondeli-test.so.1";

/// Dynamic PIE main image: `PT_PHDR`, `PT_INTERP`, one RX `PT_LOAD` covering the file.
fn dynamic_main_image() -> Vec<u8> {
    let nph = 3usize;
    let hdr_len = (EHDR64 + nph * PHDR64) as u64;
    let mut interp = INTERP_PATH.as_bytes().to_vec();
    interp.push(0);
    let code = [0x90u8; 16];
    let total = hdr_len + interp.len() as u64 + code.len() as u64;
    let mut payload = interp.clone();
    payload.extend_from_slice(&code);
    make_elf64(
        3,
        &[
            Phdr {
                p_type: PT_PHDR,
                flags: 4,
                off: EHDR64 as u64,
                vaddr: EHDR64 as u64,
                filesz: (nph * PHDR64) as u64,
                memsz: (nph * PHDR64) as u64,
            },
            Phdr {
                p_type: PT_INTERP,
                flags: 4,
                off: hdr_len,
                vaddr: hdr_len,
                filesz: interp.len() as u64,
                memsz: interp.len() as u64,
            },
            Phdr {
                p_type: PT_LOAD,
                flags: 5,
                off: 0,
                vaddr: 0,
                filesz: total,
                memsz: total,
            },
        ],
        &payload,
        hdr_len + interp.len() as u64,
    )
}

/// `ET_DYN` interpreter image with one RX `PT_LOAD` and entry at offset `0x80`.
fn interp_image() -> Vec<u8> {
    let payload = vec![0xccu8; 0x100];
    let total = (EHDR64 + PHDR64 + payload.len()) as u64;
    make_elf64(
        3,
        &[Phdr {
            p_type: PT_LOAD,
            flags: 5,
            off: 0,
            vaddr: 0,
            filesz: total,
            memsz: total + 0x2000,
        }],
        &payload,
        0x80,
    )
}

/// Decoded `argc` and `auxv` of an initial SysV stack frame.
struct InitialFrame {
    argc: u64,
    auxv: Vec<AuxvPair>,
}

fn read_auxv(mmu: &mut SoftMmu, sp: u64) -> InitialFrame {
    let word = |mmu: &mut SoftMmu, at: u64| -> u64 {
        mmu.read_int(Address::new(RAM, at), 8, Endianness::Little)
            .expect("stack word") as u64
    };
    let argc = word(mmu, sp);
    let mut cur = sp + 8 * (argc + 2);
    while word(mmu, cur) != 0 {
        cur += 8;
    }
    cur += 8;
    let mut auxv = Vec::new();
    loop {
        let key = word(mmu, cur);
        let value = word(mmu, cur + 8);
        auxv.push(AuxvPair { key, value });
        cur += 16;
        if key == AT_NULL {
            break;
        }
    }
    InitialFrame { argc, auxv }
}

#[test]
fn pt_interp_parse_and_full_dynamic_auxv() {
    let main = dynamic_main_image();
    let info = ElfAuxvInfo::parse(&main).expect("parse main");
    assert!(info.is_pie && info.has_interp && info.is_64 && !info.big_endian);
    assert_eq!(info.machine, 62);
    assert_eq!(info.phnum, 3);
    assert_eq!(info.phent, PHDR64 as u64);
    assert_eq!(info.phdr_vaddr, EHDR64 as u64);
    assert_eq!(info.interp_path(&main), Some(INTERP_PATH.as_bytes()));
    let phdrs = ElfAuxvInfo::program_headers(&main).expect("phdrs");
    assert_eq!(phdrs.len(), 3);
    assert_eq!(phdrs[1].p_type, PT_INTERP);
    // Truncated images fail closed.
    assert!(ElfAuxvInfo::parse(&main[..40]).is_none());
    assert!(ElfAuxvInfo::program_headers(&main[..EHDR64 + 10]).is_none());

    let isa = x64_isa();
    let mut env = LinuxUserEnv::new();
    env.register_guest_file(INTERP_PATH, interp_image());
    let mut cpu = CpuState::new(&isa);
    let mut mmu = SoftMmu::new();
    let report = env
        .load_elf_executable(
            &mut cpu,
            &mut mmu,
            &isa,
            &ElfExecRequest {
                image: &main,
                argv: &["/bin/dyn-test", "arg1"],
                envp: &["K=V"],
            },
        )
        .expect("dynamic load");
    let interp_base = report.interp_base.expect("interp mapped");
    let interp_entry = report.interp_entry.expect("interp entry");
    assert_eq!(report.interp_path.as_deref(), Some(INTERP_PATH));
    assert_eq!(interp_entry, interp_base + 0x80);
    assert_eq!(report.initial_pc, interp_entry);
    assert_eq!(cpu.pc.offset, interp_entry);
    assert_eq!(report.load_bias, 0x40_0000);
    assert_eq!(report.main_entry, 0x40_0000 + info.entry);
    let main_end = 0x40_0000 + info.max_load_end;
    assert!(
        interp_base >= main_end,
        "interp must not overlap the main image"
    );
    assert!(report.brk_base > main_end);
    // Interpreter bytes are really mapped at interp_base.
    assert_eq!(read_mem(&mut mmu, interp_base, 4), b"\x7fELF");
    assert_eq!(read_mem(&mut mmu, interp_entry, 1), [0xcc]);

    let sp = cpu.get_reg(&isa, "RSP").expect("rsp") as u64;
    assert_eq!(sp, report.initial_sp);
    let frame = read_auxv(&mut mmu, sp);
    assert_eq!(frame.argc, 2);
    let get = |k: u64| frame.auxv.iter().find(|e| e.key == k).map(|e| e.value);
    assert_eq!(get(AT_PHDR), Some(0x40_0000 + EHDR64 as u64));
    assert_eq!(get(AT_PHENT), Some(PHDR64 as u64));
    assert_eq!(get(AT_PHNUM), Some(3));
    assert_eq!(get(AT_PAGESZ), Some(4096));
    assert_eq!(get(AT_BASE), Some(interp_base));
    assert_eq!(get(AT_FLAGS), Some(0));
    assert_eq!(get(AT_ENTRY), Some(report.main_entry));
    for key in [AT_UID, AT_EUID, AT_GID, AT_EGID] {
        assert_eq!(get(key), Some(1000));
    }
    assert_eq!(get(AT_SECURE), Some(0));
    let random = get(AT_RANDOM).expect("AT_RANDOM");
    assert_eq!(read_mem(&mut mmu, random, 16).len(), 16);
    let execfn = get(AT_EXECFN).expect("AT_EXECFN");
    assert_eq!(read_mem(&mut mmu, execfn, 13), b"/bin/dyn-test");
    assert_eq!(
        frame.auxv.last(),
        Some(&AuxvPair {
            key: AT_NULL,
            value: 0
        })
    );
    // The report mirrors the explicit auxv handed to the stack builder.
    assert!(report.auxv.iter().all(|e| get(e.key) == Some(e.value)));
}

#[test]
fn pt_interp_unavailable_fails_closed_and_static_runs_main_entry() {
    let isa = x64_isa();
    let main = dynamic_main_image();
    let mut env = LinuxUserEnv::new();
    let mut cpu = CpuState::new(&isa);
    let mut mmu = SoftMmu::new();
    let req = ElfExecRequest {
        image: &main,
        argv: &["x"],
        envp: &[],
    };
    let err = env
        .load_elf_executable(&mut cpu, &mut mmu, &isa, &req)
        .expect_err("no interpreter source configured");
    assert_eq!(
        err,
        ElfLoadError::InterpreterUnavailable {
            path: INTERP_PATH.to_string(),
            errno: ENOENT,
        }
    );
    // A corrupt interpreter is rejected, never executed.
    env.register_guest_file(INTERP_PATH, b"\x7fELF-not-really".to_vec());
    assert!(matches!(
        env.load_elf_executable(&mut cpu, &mut mmu, &isa, &req),
        Err(ElfLoadError::BadInterpreter { .. })
    ));
    // Static images start at their own entry with no AT_BASE interpreter.
    let stat = interp_image();
    let mut env = LinuxUserEnv::new();
    let mut mmu = SoftMmu::new();
    let report = env
        .load_elf_executable(
            &mut cpu,
            &mut mmu,
            &isa,
            &ElfExecRequest {
                image: &stat,
                argv: &["s"],
                envp: &[],
            },
        )
        .expect("static-pie load");
    assert_eq!(report.interp_base, None);
    assert_eq!(report.initial_pc, report.main_entry);
    assert_eq!(report.main_entry, 0x40_0080);
}

// SPDX-License-Identifier: MIT OR Apache-2.0
//! Wave-21 integration tests for Win32 PE32+/PE32 (`Win32UserEnv`) and Darwin Mach-O 64-bit
//! (`DarwinUserEnv` on `x86_64` & `arm64`): image loading, relocations, IAT thunking, PEB/TEB,
//! kernel32/ntdll/CRT APIs, direct NT syscalls, XNU BSD syscalls + carry-flag errno, Mach traps,
//! commpage/TLS, Universal/Fat slices, and `HostFsPolicy` jailing.

#![cfg(not(target_arch = "wasm32"))]
#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use gndli_core::{Address, Endianness};
use gndli_emu::darwin_user::bsd_syscalls::{
    SYS_ACCESS, SYS_BSDTHREAD_REGISTER, SYS_CLOSE, SYS_CLOSE_NOCANCEL, SYS_CSOPS, SYS_EXIT,
    SYS_FCNTL, SYS_FSTAT64, SYS_GETENTROPY, SYS_GETEUID, SYS_GETPID, SYS_GETTIMEOFDAY, SYS_GETUID,
    SYS_IOCTL, SYS_ISSETUGID, SYS_LSEEK, SYS_MMAP, SYS_MPROTECT, SYS_MUNMAP, SYS_OPEN,
    SYS_OPEN_NOCANCEL, SYS_READ, SYS_READ_NOCANCEL, SYS_STAT64, SYS_SYSCTL, SYS_SYSCTLBYNAME,
    SYS_WRITE, SYS_WRITE_NOCANCEL,
};
use gndli_emu::darwin_user::mach_traps::{
    KERN_INVALID_ARGUMENT, KERN_SUCCESS, MACH_TRAP_ABSOLUTE_TIME, MACH_TRAP_HOST_SELF,
    MACH_TRAP_MACH_MSG, MACH_TRAP_REPLY_PORT, MACH_TRAP_TASK_SELF, MACH_TRAP_THREAD_SELF,
    MACH_TRAP_VM_ALLOCATE, MACH_TRAP_VM_DEALLOCATE,
};
use gndli_emu::darwin_user::{
    ARM64_FASTTRAP_MACH_ABSOLUTE_TIME, MACH_HOST_SELF_PORT, MACH_TASK_SELF_PORT,
    MACH_THREAD_SELF_PORT, SYSCALL_CLASS_MACH, SYSCALL_CLASS_UNIX,
};
use gndli_emu::win32_user::WIN32_STDOUT_HANDLE;
use gndli_emu::win32_user::ntdll::{
    SSN_NT_ALLOCATE_VIRTUAL_MEMORY, SSN_NT_FREE_VIRTUAL_MEMORY, SSN_NT_PROTECT_VIRTUAL_MEMORY,
    SSN_NT_TERMINATE_PROCESS, SSN_NT_WRITE_FILE, STATUS_INVALID_PARAMETER, STATUS_NO_MEMORY,
    STATUS_SUCCESS,
};
use gndli_emu::{
    CpuState, DarwinExecRequest, DarwinLoadError, DarwinUserEnv, EmuExit, Emulator, HostFsMode,
    HostFsPolicy, LinuxUserConfig, LinuxUserConfigError, NondetSource, PagePerm, SoftMmu,
    SyscallHandler, SyscallKind, Win32ExecRequest, Win32LoadError, Win32UserEnv, is_macho_image,
    is_pe_image,
};
use gndli_sleigh::{CompiledIsa, IsaInfo, LanguageRegistry, RegistryLoadOptions};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
const PE_BASE_64: u64 = 0x0000_0001_4000_0000;
const PE_BASE_32: u64 = 0x0040_0000;
const RVA_TEXT: u32 = 0x1000;
const RVA_RDATA: u32 = 0x2000;
const RVA_DATA: u32 = 0x3000;
const RVA_RELOC: u32 = 0x4000;
const MACHO_TEXT_VA: u64 = 0x0000_0001_0000_0000;
const MACHO_DATA_VA: u64 = 0x0000_0001_0000_4000;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("gndli-w21-os-{tag}-{}-{n}", std::process::id()));
        let _rm = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        Self(dir)
    }
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _rm = std::fs::remove_dir_all(&self.0);
    }
}

fn load_isa(id: &str, cspec: Option<&str>) -> Arc<CompiledIsa> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../gndli-specs/data");
    let mut reg = LanguageRegistry::new();
    assert!(reg.scan_processors_dir(&dir).expect("scan specs") > 0);
    Arc::new(
        reg.load_language_with_options(id, cspec, RegistryLoadOptions::with_hot_isa())
            .expect("load isa"),
    )
}

fn isa_x64_win() -> Arc<CompiledIsa> {
    static ISA: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    Arc::clone(ISA.get_or_init(|| load_isa("x86:LE:64:default", Some("windows"))))
}
fn isa_x86_win() -> Arc<CompiledIsa> {
    static ISA: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    Arc::clone(ISA.get_or_init(|| load_isa("x86:LE:32:default", Some("windows"))))
}
fn isa_x64_mac() -> Arc<CompiledIsa> {
    static ISA: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    Arc::clone(ISA.get_or_init(|| load_isa("x86:LE:64:default", Some("gcc"))))
}
fn isa_a64_mac() -> Arc<CompiledIsa> {
    static ISA: OnceLock<Arc<CompiledIsa>> = OnceLock::new();
    Arc::clone(ISA.get_or_init(|| load_isa("AARCH64:LE:64:v8A", Some("default"))))
}

struct SharedHandler<T>(Arc<Mutex<T>>);
impl<T: SyscallHandler> SyscallHandler for SharedHandler<T> {
    fn handle_syscall(
        &mut self,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        addr: Address,
        kind: SyscallKind,
        nondet: Option<&mut dyn NondetSource>,
    ) -> Result<Option<i32>, EmuExit> {
        self.0
            .lock()
            .expect("lock")
            .handle_syscall(cpu, mmu, isa, addr, kind, nondet)
    }
}

fn put32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}
fn p32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn p64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn rd(emu: &mut Emulator, va: u64, sz: usize) -> u64 {
    let ram = emu.isa_info().default_space;
    emu.mmu_mut()
        .read_int(Address::new(ram, va), sz, Endianness::Little)
        .expect("read") as u64
}

fn build_synthetic_pe(
    is_64: bool,
    code: &[u8],
    imports: &[(&str, &[&str])],
    data_bytes: &[u8],
    reloc_offs: &[u16],
) -> (Vec<u8>, Vec<u32>) {
    let ptr_sz: usize = if is_64 { 8 } else { 4 };
    let mut rdata = vec![0u8; 0x1000];
    let desc_count = imports.len();
    let mut cur = ((desc_count + 1) * 20 + 7) & !7;
    let mut iat_rvas = Vec::new();
    for (idx, (dll, funcs)) in imports.iter().enumerate() {
        let ilt_off = cur;
        cur += (funcs.len() + 1) * ptr_sz;
        let iat_off = cur;
        cur += (funcs.len() + 1) * ptr_sz;
        let dll_off = cur;
        rdata[dll_off..dll_off + dll.len()].copy_from_slice(dll.as_bytes());
        cur = (dll_off + dll.len() + 2) & !1;
        for (fi, func) in funcs.iter().enumerate() {
            let hn_off = cur;
            rdata[hn_off + 2..hn_off + 2 + func.len()].copy_from_slice(func.as_bytes());
            cur = (hn_off + 2 + func.len() + 2) & !1;
            let hn_rva = RVA_RDATA + hn_off as u32;
            let (is, ias) = (ilt_off + fi * ptr_sz, iat_off + fi * ptr_sz);
            if is_64 {
                let raw = u64::from(hn_rva).to_le_bytes();
                rdata[is..is + 8].copy_from_slice(&raw);
                rdata[ias..ias + 8].copy_from_slice(&raw);
            } else {
                let raw = hn_rva.to_le_bytes();
                rdata[is..is + 4].copy_from_slice(&raw);
                rdata[ias..ias + 4].copy_from_slice(&raw);
            }
            iat_rvas.push(RVA_RDATA + ias as u32);
        }
        let d = idx * 20;
        put32(&mut rdata, d, RVA_RDATA + ilt_off as u32);
        put32(&mut rdata, d + 12, RVA_RDATA + dll_off as u32);
        put32(&mut rdata, d + 16, RVA_RDATA + iat_off as u32);
    }
    let mut reloc = vec![0u8; 0x200];
    let reloc_size = if reloc_offs.is_empty() {
        0u32
    } else {
        let bs = (8 + reloc_offs.len() * 2 + 3) & !3;
        put32(&mut reloc, 0, RVA_DATA);
        put32(&mut reloc, 4, bs as u32);
        let kind: u16 = if is_64 { 10 } else { 3 };
        for (i, &off) in reloc_offs.iter().enumerate() {
            let e = (kind << 12) | (off & 0x0fff);
            reloc[8 + i * 2..10 + i * 2].copy_from_slice(&e.to_le_bytes());
        }
        bs as u32
    };
    let mut img = vec![0u8; 0x2200];
    img[0..2].copy_from_slice(b"MZ");
    put32(&mut img, 0x3c, 0x80);
    img[0x80..0x84].copy_from_slice(b"PE\0\0");
    let opt_size: u16 = if is_64 { 240 } else { 224 };
    img[0x84..0x86].copy_from_slice(&(if is_64 { 0x8664u16 } else { 0x014c }).to_le_bytes());
    img[0x86..0x88].copy_from_slice(&4u16.to_le_bytes());
    img[0x94..0x96].copy_from_slice(&opt_size.to_le_bytes());
    img[0x96..0x98].copy_from_slice(&0x0022u16.to_le_bytes());
    let opt = 0x98usize;
    img[opt..opt + 2].copy_from_slice(&(if is_64 { 0x020bu16 } else { 0x010b }).to_le_bytes());
    put32(&mut img, opt + 16, RVA_TEXT);
    if is_64 {
        img[opt + 24..opt + 32].copy_from_slice(&PE_BASE_64.to_le_bytes());
    } else {
        put32(&mut img, opt + 28, PE_BASE_32 as u32);
    }
    for (o, v) in [(32, 0x1000), (36, 0x0200), (56, 0x5000), (60, 0x0400)] {
        put32(&mut img, opt + o, v);
    }
    img[opt + 68..opt + 70].copy_from_slice(&3u16.to_le_bytes());
    let nd = opt + if is_64 { 108 } else { 92 };
    put32(&mut img, nd, 16);
    if !imports.is_empty() {
        put32(&mut img, nd + 12, RVA_RDATA);
        put32(&mut img, nd + 16, ((desc_count + 1) * 20) as u32);
    }
    if reloc_size > 0 {
        put32(&mut img, nd + 44, RVA_RELOC);
        put32(&mut img, nd + 48, reloc_size);
    }
    let secs: [(&[u8; 8], u32, u32, u32, u32); 4] = [
        (b".text\0\0\0", RVA_TEXT, 0x0600, 0x0400, 0x6000_0020),
        (b".rdata\0\0", RVA_RDATA, 0x1000, 0x0a00, 0x4000_0040),
        (b".data\0\0\0", RVA_DATA, 0x0600, 0x1a00, 0xc000_0040),
        (b".reloc\0\0", RVA_RELOC, 0x0200, 0x2000, 0x4200_0040),
    ];
    for (i, (name, va, rsize, rptr, chars)) in secs.into_iter().enumerate() {
        let p = opt + usize::from(opt_size) + i * 40;
        img[p..p + 8].copy_from_slice(name);
        for (o, v) in [(8, 0x1000), (12, va), (16, rsize), (20, rptr), (36, chars)] {
            put32(&mut img, p + o, v);
        }
    }
    img[0x0400..0x0400 + code.len()].copy_from_slice(code);
    img[0x0a00..0x0a00 + rdata.len()].copy_from_slice(&rdata);
    img[0x1a00..0x1a00 + data_bytes.len()].copy_from_slice(data_bytes);
    img[0x2000..0x2000 + reloc.len()].copy_from_slice(&reloc);
    (img, iat_rvas)
}

fn emit_call_iat64(code: &mut Vec<u8>, iat_rva: u32) {
    let disp = (iat_rva as i32).wrapping_sub((RVA_TEXT + code.len() as u32 + 6) as i32);
    code.extend_from_slice(&[0xff, 0x15]);
    code.extend_from_slice(&disp.to_le_bytes());
}

fn emit_lea_rip64(code: &mut Vec<u8>, reg_bits: u8, target_rva: u32) {
    let rex = 0x48 | ((reg_bits >> 3) << 2);
    let modrm = 0x05 | ((reg_bits & 7) << 3);
    let disp = (target_rva as i32).wrapping_sub((RVA_TEXT + code.len() as u32 + 7) as i32);
    code.extend_from_slice(&[rex, 0x8d, modrm]);
    code.extend_from_slice(&disp.to_le_bytes());
}

fn build_macho64(is_arm64: bool, use_lc_main: bool, code: &[u8], data: &[u8]) -> Vec<u8> {
    let mut cmds = Vec::new();
    for (name, vmaddr, vmsize, fileoff, filesize, prot) in [
        ("__PAGEZERO", 0u64, 0x1_0000_0000u64, 0u64, 0u64, 0u32),
        ("__TEXT", MACHO_TEXT_VA, 0x2000, 0, 0x2000, 5),
        ("__DATA", MACHO_DATA_VA, 0x2000, 0x2000, 0x1000, 3),
    ] {
        p32(&mut cmds, 0x19);
        p32(&mut cmds, 72);
        let mut nm = [0u8; 16];
        nm[..name.len()].copy_from_slice(name.as_bytes());
        cmds.extend_from_slice(&nm);
        for w in [vmaddr, vmsize, fileoff, filesize] {
            p64(&mut cmds, w);
        }
        for w in [prot, prot, 0, 0] {
            p32(&mut cmds, w);
        }
    }
    let dyld = b"/usr/lib/dyld\0\0\0";
    for w in [0x0eu32, (12 + dyld.len()) as u32, 12] {
        p32(&mut cmds, w);
    }
    cmds.extend_from_slice(dyld);
    let entry_va = MACHO_TEXT_VA + 0x1000;
    if use_lc_main {
        p32(&mut cmds, 0x8000_0028);
        p32(&mut cmds, 24);
        p64(&mut cmds, 0x1000);
        p64(&mut cmds, 0);
    } else {
        let (fl, sl, po) = if is_arm64 {
            (6u32, 272, 256)
        } else {
            (4, 168, 128)
        };
        for w in [0x05u32, (16 + sl) as u32, fl, (sl / 4) as u32] {
            p32(&mut cmds, w);
        }
        let mut st = vec![0u8; sl];
        st[po..po + 8].copy_from_slice(&entry_va.to_le_bytes());
        cmds.extend_from_slice(&st);
    }
    let mut img = vec![0u8; 0x3000];
    let cpu = if is_arm64 {
        0x0100_000cu32
    } else {
        0x0100_0007
    };
    let hdr = [
        (0, 0xfeed_facf),
        (4, cpu),
        (8, 3),
        (12, 2),
        (16, 5),
        (20, cmds.len() as u32),
    ];
    for (o, v) in hdr {
        put32(&mut img, o, v);
    }
    img[32..32 + cmds.len()].copy_from_slice(&cmds);
    img[0x1000..0x1000 + code.len()].copy_from_slice(code);
    img[0x2000..0x2000 + data.len()].copy_from_slice(data);
    img
}

fn build_fat_macho(slices: &[(u32, &[u8])]) -> Vec<u8> {
    let mut out = vec![0u8; 0x1000];
    out[0..4].copy_from_slice(&0xcafe_babeu32.to_be_bytes());
    out[4..8].copy_from_slice(&(slices.len() as u32).to_be_bytes());
    for (i, &(cpu, bytes)) in slices.iter().enumerate() {
        let off = out.len() as u32;
        out.extend_from_slice(bytes);
        let p = 8 + i * 20;
        out[p..p + 4].copy_from_slice(&cpu.to_be_bytes());
        out[p + 8..p + 12].copy_from_slice(&off.to_be_bytes());
        out[p + 12..p + 16].copy_from_slice(&(bytes.len() as u32).to_be_bytes());
        out[p + 16..p + 20].copy_from_slice(&12u32.to_be_bytes());
    }
    out
}

fn run_pe(
    isa: Arc<CompiledIsa>,
    mut env: Win32UserEnv,
    req: &Win32ExecRequest<'_>,
) -> (
    Emulator,
    Arc<Mutex<Win32UserEnv>>,
    gndli_emu::Win32LoadReport,
    EmuExit,
) {
    let mut emu = Emulator::from_compiled_isa(isa);
    let isa_info = emu.isa_info().clone();
    let mut cpu = emu.cpu().clone();
    let rep = env
        .load_pe_executable(&mut cpu, emu.mmu_mut(), &isa_info, req)
        .expect("load PE");
    let pc = cpu.pc;
    *emu.cpu_mut() = cpu;
    emu.set_pc(pc);
    let shared = Arc::new(Mutex::new(env));
    emu.set_syscall_handler(Some(Box::new(SharedHandler(Arc::clone(&shared)))));
    let exit = emu.run(10_000);
    (emu, shared, rep, exit)
}

fn run_macho(
    isa: Arc<CompiledIsa>,
    mut env: DarwinUserEnv,
    req: &DarwinExecRequest<'_>,
) -> (
    Emulator,
    Arc<Mutex<DarwinUserEnv>>,
    gndli_emu::DarwinLoadReport,
    EmuExit,
) {
    let mut emu = Emulator::from_compiled_isa(isa);
    let isa_info = emu.isa_info().clone();
    let mut cpu = emu.cpu().clone();
    let rep = env
        .load_macho_executable(&mut cpu, emu.mmu_mut(), &isa_info, req)
        .expect("load");
    let pc = cpu.pc;
    *emu.cpu_mut() = cpu;
    emu.set_pc(pc);
    let shared = Arc::new(Mutex::new(env));
    emu.set_syscall_handler(Some(Box::new(SharedHandler(Arc::clone(&shared)))));
    let exit = emu.run(10_000);
    (emu, shared, rep, exit)
}

#[test]
fn win32_pe64_stdio_heap_virtual_alloc_teb_peb_and_exit() {
    let imports: &[(&str, &[&str])] = &[(
        "kernel32.dll",
        &[
            "GetProcessHeap",
            "HeapAlloc",
            "GetStdHandle",
            "WriteFile",
            "VirtualAlloc",
            "VirtualProtect",
            "VirtualFree",
            "HeapFree",
            "ExitProcess",
        ],
    )];
    let iat = build_synthetic_pe(true, &[0x90], imports, b"Hello Win32!\n", &[]).1;
    let mut code = Vec::new();
    code.extend_from_slice(&[
        0x48, 0x83, 0xec, 0x38, 0x65, 0x48, 0x8b, 0x04, 0x25, 0x30, 0, 0, 0,
    ]);
    emit_lea_rip64(&mut code, 3, RVA_DATA + 0x100);
    code.extend_from_slice(&[
        0x48, 0x89, 0x03, 0x65, 0x48, 0x8b, 0x04, 0x25, 0x60, 0, 0, 0, 0x48, 0x89, 0x43, 8,
    ]);
    emit_call_iat64(&mut code, iat[0]);
    code.extend_from_slice(&[
        0x49, 0x89, 0xc4, 0x4c, 0x89, 0xe1, 0xba, 8, 0, 0, 0, 0x41, 0xb8, 64, 0, 0, 0,
    ]);
    emit_call_iat64(&mut code, iat[1]);
    code.extend_from_slice(&[0x49, 0x89, 0xc5]);
    emit_lea_rip64(&mut code, 6, RVA_DATA);
    code.extend_from_slice(&[
        0x4c, 0x89, 0xef, 0xb9, 13, 0, 0, 0, 0xf3, 0xa4, 0xb9, 0xf5, 0xff, 0xff, 0xff,
    ]);
    emit_call_iat64(&mut code, iat[2]);
    code.extend_from_slice(&[
        0x49, 0x89, 0xc6, 0x4c, 0x89, 0xf1, 0x4c, 0x89, 0xea, 0x41, 0xb8, 13, 0, 0, 0,
    ]);
    emit_lea_rip64(&mut code, 9, RVA_DATA + 0x110);
    code.extend_from_slice(&[0x48, 0xc7, 0x44, 0x24, 0x20, 0, 0, 0, 0]);
    emit_call_iat64(&mut code, iat[3]);
    code.extend_from_slice(&[
        0x31, 0xc9, 0xba, 0, 0x20, 0, 0, 0x41, 0xb8, 0, 0x30, 0, 0, 0x41, 0xb9, 4, 0, 0, 0,
    ]);
    emit_call_iat64(&mut code, iat[4]);
    code.extend_from_slice(&[0x49, 0x89, 0xc7, 0x41, 0xc7, 0x07, 0x78, 0x56, 0x34, 0x12]);
    code.extend_from_slice(&[
        0x4c, 0x89, 0xf9, 0xba, 0, 0x20, 0, 0, 0x41, 0xb8, 2, 0, 0, 0,
    ]);
    emit_lea_rip64(&mut code, 9, RVA_DATA + 0x118);
    emit_call_iat64(&mut code, iat[5]);
    code.extend_from_slice(&[0x4c, 0x89, 0xf9, 0x31, 0xd2, 0x41, 0xb8, 0, 0x80, 0, 0]);
    emit_call_iat64(&mut code, iat[6]);
    code.extend_from_slice(&[0x4c, 0x89, 0xe1, 0x31, 0xd2, 0x4d, 0x89, 0xe8]);
    emit_call_iat64(&mut code, iat[7]);
    code.extend_from_slice(&[0xb9, 42, 0, 0, 0]);
    emit_call_iat64(&mut code, iat[8]);

    let (pe_bytes, _) = build_synthetic_pe(true, &code, imports, b"Hello Win32!\n", &[]);
    assert!(is_pe_image(&pe_bytes));
    let (mut emu, shared, rep, exit) = run_pe(
        isa_x64_win(),
        Win32UserEnv::new(),
        &Win32ExecRequest {
            image: &pe_bytes,
            argv: &["test.exe", "--flag"],
            envp: &["FOO=BAR"],
            base_override: None,
        },
    );
    assert!(rep.is_64 && rep.imports_patched == 9);
    assert_eq!(exit, EmuExit::SyscallExit(42));
    assert_eq!(shared.lock().expect("lock").stdout(), b"Hello Win32!\n");
    let base = rep.image_base + u64::from(RVA_DATA);
    assert_eq!(rd(&mut emu, base + 0x100, 8), rep.teb_addr);
    assert_eq!(rd(&mut emu, base + 0x108, 8), rep.peb_addr);
    assert_eq!(rd(&mut emu, base + 0x110, 4), 13);
    assert_eq!(rd(&mut emu, base + 0x118, 4), 4);
}

#[test]
fn win32_pe64_relocs_getprocaddress_tls_crt_and_direct_nt_syscall() {
    let imports: &[(&str, &[&str])] = &[
        (
            "kernel32.dll",
            &[
                "GetModuleHandleA",
                "GetProcAddress",
                "TlsAlloc",
                "TlsSetValue",
                "TlsGetValue",
                "TlsFree",
                "SetLastError",
                "GetLastError",
                "IsDebuggerPresent",
            ],
        ),
        (
            "ucrtbase.dll",
            &["puts", "printf", "malloc", "memset", "strlen", "free"],
        ),
    ];
    let mut data = vec![0u8; 0x200];
    data[0..8].copy_from_slice(&(PE_BASE_64 + u64::from(RVA_DATA) + 0x20).to_le_bytes());
    data[0x20..0x2d].copy_from_slice(b"kernel32.dll\0");
    data[0x30..0x44].copy_from_slice(b"GetCurrentProcessId\0");
    data[0x50..0x59].copy_from_slice(b"crt-puts\0");
    data[0x60..0x76].copy_from_slice(b"pid=%d err=%u tls=%x\n\0");
    data[0x90..0x9b].copy_from_slice(b"nt-direct!\n");

    let iat = build_synthetic_pe(true, &[0x90], imports, &data, &[0]).1;
    let mut code = Vec::new();
    code.extend_from_slice(&[0x48, 0x83, 0xec, 0x58]);
    emit_lea_rip64(&mut code, 0, RVA_DATA);
    code.extend_from_slice(&[0x48, 0x8b, 0x08]);
    emit_call_iat64(&mut code, iat[0]);
    code.extend_from_slice(&[0x48, 0x89, 0xc1]);
    emit_lea_rip64(&mut code, 2, RVA_DATA + 0x30);
    emit_call_iat64(&mut code, iat[1]);
    code.extend_from_slice(&[0xff, 0xd0, 0x49, 0x89, 0xc4]);
    emit_call_iat64(&mut code, iat[2]);
    code.extend_from_slice(&[0x49, 0x89, 0xc6, 0x4c, 0x89, 0xf1, 0xba, 0xcd, 0xab, 0, 0]);
    emit_call_iat64(&mut code, iat[3]);
    code.extend_from_slice(&[0x4c, 0x89, 0xf1]);
    emit_call_iat64(&mut code, iat[4]);
    code.extend_from_slice(&[0x49, 0x89, 0xc5, 0x4c, 0x89, 0xf1]);
    emit_call_iat64(&mut code, iat[5]);
    code.extend_from_slice(&[0xb9, 77, 0, 0, 0]);
    emit_call_iat64(&mut code, iat[6]);
    emit_call_iat64(&mut code, iat[7]);
    code.extend_from_slice(&[0x49, 0x89, 0xc6]);
    emit_call_iat64(&mut code, iat[8]);
    code.extend_from_slice(&[0x49, 0x01, 0xc6]);
    emit_lea_rip64(&mut code, 1, RVA_DATA + 0x50);
    emit_call_iat64(&mut code, iat[9]);
    emit_lea_rip64(&mut code, 1, RVA_DATA + 0x60);
    code.extend_from_slice(&[0x4c, 0x89, 0xe2, 0x4d, 0x89, 0xf0, 0x4d, 0x89, 0xe9]);
    emit_call_iat64(&mut code, iat[10]);
    code.extend_from_slice(&[0xb9, 16, 0, 0, 0]);
    emit_call_iat64(&mut code, iat[11]);
    code.extend_from_slice(&[
        0x49, 0x89, 0xc7, 0x4c, 0x89, 0xf9, 0xba, b'A', 0, 0, 0, 0x41, 0xb8, 5, 0, 0, 0,
    ]);
    emit_call_iat64(&mut code, iat[12]);
    code.extend_from_slice(&[0x41, 0xc6, 0x47, 5, 0, 0x4c, 0x89, 0xf9]);
    emit_call_iat64(&mut code, iat[13]);
    code.extend_from_slice(&[0x48, 0x89, 0xc3, 0x4c, 0x89, 0xf9]);
    emit_call_iat64(&mut code, iat[14]);
    emit_lea_rip64(&mut code, 0, RVA_DATA + 0x100);
    code.extend_from_slice(&[0x48, 0x89, 0x44, 0x24, 0x28]);
    emit_lea_rip64(&mut code, 0, RVA_DATA + 0x90);
    code.extend_from_slice(&[
        0x48, 0x89, 0x44, 0x24, 0x30, 0x48, 0xc7, 0x44, 0x24, 0x38, 11, 0, 0, 0, 0x41, 0xba,
    ]);
    code.extend_from_slice(&(WIN32_STDOUT_HANDLE as u32).to_le_bytes());
    code.extend_from_slice(&[0x31, 0xd2, 0x45, 0x31, 0xc0, 0x45, 0x31, 0xc9, 0xb8]);
    code.extend_from_slice(&SSN_NT_WRITE_FILE.to_le_bytes());
    code.extend_from_slice(&[
        0x0f, 0x05, 0x49, 0xc7, 0xc2, 0xff, 0xff, 0xff, 0xff, 0x48, 0x89, 0xda, 0xb8,
    ]);
    code.extend_from_slice(&SSN_NT_TERMINATE_PROCESS.to_le_bytes());
    code.extend_from_slice(&[0x0f, 0x05]);

    let (pe_bytes, _) = build_synthetic_pe(true, &code, imports, &data, &[0]);
    let forced_base = 0x0000_0001_5000_0000u64;
    let (_emu, shared, rep, exit) = run_pe(
        isa_x64_win(),
        Win32UserEnv::new(),
        &Win32ExecRequest {
            image: &pe_bytes,
            argv: &["reloc.exe"],
            envp: &[],
            base_override: Some(forced_base),
        },
    );
    assert_eq!((rep.image_base, rep.relocations_applied), (forced_base, 1));
    assert_eq!(exit, EmuExit::SyscallExit(5));
    assert_eq!(
        String::from_utf8_lossy(shared.lock().expect("lock").stdout()),
        "crt-puts\npid=1000 err=77 tls=abcd\nnt-direct!\n"
    );
}

#[test]
fn win32_pe32_x86_stdcall_and_fs_teb() {
    let imports: &[(&str, &[&str])] = &[
        (
            "kernel32.dll",
            &["GetStdHandle", "WriteFile", "HeapCreate", "ExitProcess"],
        ),
        ("ucrtbase.dll", &["printf"]),
    ];
    let msg = b"Win32 x86!\n";
    let mut data = vec![0u8; 0x120];
    data[..msg.len()].copy_from_slice(msg);
    data[0x10..0x19].copy_from_slice(b"%lld %d\n\0");
    let iat = build_synthetic_pe(false, &[0x90], imports, &data, &[]).1;
    let msg_va = PE_BASE_32 as u32 + RVA_DATA;
    let (fmt_va, written_va, teb_va, heap_va) = (
        msg_va + 0x10,
        msg_va + 0x100,
        msg_va + 0x104,
        msg_va + 0x108,
    );
    let (mut code, b32) = (Vec::new(), PE_BASE_32 as u32);
    code.extend_from_slice(&[0x64, 0xa1, 0x18, 0, 0, 0, 0xa3]);
    p32(&mut code, teb_va);
    code.extend_from_slice(&[0x6a, 0xf5, 0xff, 0x15]);
    p32(&mut code, b32 + iat[0]);
    code.extend_from_slice(&[0x6a, 0, 0x68]);
    p32(&mut code, written_va);
    code.extend_from_slice(&[0x6a, msg.len() as u8, 0x68]);
    p32(&mut code, msg_va);
    code.extend_from_slice(&[0x50, 0xff, 0x15]);
    p32(&mut code, b32 + iat[1]);
    code.extend_from_slice(&[0x6a, 99, 0x6a, 1, 0x6a, 2, 0x68]);
    p32(&mut code, fmt_va);
    code.extend_from_slice(&[0xff, 0x15]);
    p32(&mut code, b32 + iat[4]);
    code.extend_from_slice(&[0x83, 0xc4, 16, 0xbe, 100, 0, 0, 0]);
    let loop_top = code.len();
    code.extend_from_slice(&[0x6a, 0, 0x6a, 0, 0x6a, 0, 0xff, 0x15]);
    p32(&mut code, b32 + iat[2]);
    code.push(0x4e);
    let rel8 = (loop_top as isize - (code.len() as isize + 2)) as i8 as u8;
    code.extend_from_slice(&[0x75, rel8, 0xa3]);
    p32(&mut code, heap_va);
    code.extend_from_slice(&[0x6a, 17, 0xff, 0x15]);
    p32(&mut code, b32 + iat[3]);

    let (pe_bytes, _) = build_synthetic_pe(false, &code, imports, &data, &[]);
    let req = Win32ExecRequest {
        image: &pe_bytes,
        argv: &["app32.exe"],
        envp: &[],
        base_override: None,
    };
    let (mut emu, shared, rep, exit) = run_pe(isa_x86_win(), Win32UserEnv::new(), &req);
    assert!(!rep.is_64);
    assert_eq!(exit, EmuExit::SyscallExit(17));
    assert_eq!(
        shared.lock().expect("lock").stdout(),
        b"Win32 x86!\n4294967298 99\n"
    );
    assert_eq!(rd(&mut emu, u64::from(teb_va), 4), rep.teb_addr);
    assert_eq!(rd(&mut emu, u64::from(heap_va), 4), 0);
}

#[test]
fn win32_jailed_file_io_and_sandbox_escape_denial() {
    let tmp = TempDir::new("win32-jail");
    let root = tmp.path().join("sysroot");
    std::fs::create_dir_all(&root).expect("mkdir");
    std::fs::write(root.join("in.txt"), b"JAILED-WIN32-DATA").expect("in.txt");
    let outside = tmp.path().join("secret.txt");
    std::fs::write(&outside, b"HOST-SECRET").expect("secret");
    #[cfg(unix)]
    std::os::unix::fs::symlink(&outside, root.join("escape_link.txt")).expect("symlink");

    assert_eq!(
        Win32UserEnv::with_config(&LinuxUserConfig {
            host_fs: HostFsMode::SysrootReadOnly(root.clone()),
            allow_host_fs: true,
            policy: HostFsPolicy::DeniedBySandbox,
        })
        .unwrap_err(),
        LinuxUserConfigError::DeniedBySandbox
    );

    let imports: &[(&str, &[&str])] = &[(
        "kernel32.dll",
        &[
            "CreateFileA",
            "GetFileSizeEx",
            "SetFilePointerEx",
            "ReadFile",
            "WriteFile",
            "CloseHandle",
            "GetStdHandle",
            "ExitProcess",
        ],
    )];
    let mut data = vec![0u8; 0x300];
    data[0x00..0x11].copy_from_slice(b"C:\\..\\secret.txt\0");
    data[0x20..0x38].copy_from_slice(b"\\\\host\\share\\secret.txt\0");
    data[0x40..0x53].copy_from_slice(b"C:\\escape_link.txt\0");
    data[0x60..0x6a].copy_from_slice(b"C:\\in.txt\0");
    data[0x80..0x8b].copy_from_slice(b"C:\\out.txt\0");

    let iat = build_synthetic_pe(true, &[0x90], imports, &data, &[]).1;
    let mut code = vec![0x48, 0x83, 0xec, 0x58];
    let emit_create = |c: &mut Vec<u8>, path_rva: u32, access: u32, disp: u32| {
        emit_lea_rip64(c, 1, path_rva);
        c.push(0xba);
        c.extend_from_slice(&access.to_le_bytes());
        c.extend_from_slice(&[
            0x45, 0x31, 0xc0, 0x45, 0x31, 0xc9, 0x48, 0xc7, 0x44, 0x24, 0x20,
        ]);
        c.extend_from_slice(&disp.to_le_bytes());
        c.extend_from_slice(&[
            0x48, 0xc7, 0x44, 0x24, 0x28, 0, 0, 0, 0, 0x48, 0xc7, 0x44, 0x24, 0x30, 0, 0, 0, 0,
        ]);
        emit_call_iat64(c, iat[0]);
    };
    emit_lea_rip64(&mut code, 3, RVA_DATA + 0x100);
    for (idx, p) in [RVA_DATA, RVA_DATA + 0x20, RVA_DATA + 0x40]
        .iter()
        .enumerate()
    {
        emit_create(&mut code, *p, 0x8000_0000, 3);
        code.extend_from_slice(&[0x48, 0x89, 0x43, (idx * 8) as u8]);
    }
    emit_create(&mut code, RVA_DATA + 0x60, 0x8000_0000, 3);
    code.extend_from_slice(&[0x49, 0x89, 0xc4, 0x4c, 0x89, 0xe1]);
    emit_lea_rip64(&mut code, 2, RVA_DATA + 0x120);
    emit_call_iat64(&mut code, iat[1]);
    code.extend_from_slice(&[
        0x4c, 0x89, 0xe1, 0xba, 7, 0, 0, 0, 0x45, 0x31, 0xc0, 0x41, 0xb9, 0, 0, 0, 0,
    ]);
    emit_call_iat64(&mut code, iat[2]);
    code.extend_from_slice(&[0x4c, 0x89, 0xe1]);
    emit_lea_rip64(&mut code, 2, RVA_DATA + 0x200);
    code.extend_from_slice(&[0x41, 0xb8, 10, 0, 0, 0]);
    emit_lea_rip64(&mut code, 9, RVA_DATA + 0x128);
    code.extend_from_slice(&[0x48, 0xc7, 0x44, 0x24, 0x20, 0, 0, 0, 0]);
    emit_call_iat64(&mut code, iat[3]);
    code.extend_from_slice(&[0x4c, 0x89, 0xe1]);
    emit_call_iat64(&mut code, iat[5]);
    emit_create(&mut code, RVA_DATA + 0x80, 0x4000_0000, 2);
    code.extend_from_slice(&[0x49, 0x89, 0xc5, 0x4c, 0x89, 0xe9]);
    emit_lea_rip64(&mut code, 2, RVA_DATA + 0x200);
    code.extend_from_slice(&[0x41, 0xb8, 10, 0, 0, 0]);
    emit_lea_rip64(&mut code, 9, RVA_DATA + 0x130);
    code.extend_from_slice(&[0x48, 0xc7, 0x44, 0x24, 0x20, 0, 0, 0, 0]);
    emit_call_iat64(&mut code, iat[4]);
    code.extend_from_slice(&[0x4c, 0x89, 0xe9]);
    emit_call_iat64(&mut code, iat[5]);
    code.extend_from_slice(&[0xb9, 0xf5, 0xff, 0xff, 0xff]);
    emit_call_iat64(&mut code, iat[6]);
    code.extend_from_slice(&[0x48, 0x89, 0xc1]);
    emit_lea_rip64(&mut code, 2, RVA_DATA + 0x200);
    code.extend_from_slice(&[0x41, 0xb8, 10, 0, 0, 0]);
    emit_lea_rip64(&mut code, 9, RVA_DATA + 0x134);
    code.extend_from_slice(&[0x48, 0xc7, 0x44, 0x24, 0x20, 0, 0, 0, 0]);
    emit_call_iat64(&mut code, iat[4]);
    code.extend_from_slice(&[0x31, 0xc9]);
    emit_call_iat64(&mut code, iat[7]);

    let (pe_bytes, _) = build_synthetic_pe(true, &code, imports, &data, &[]);
    let rw_env = Win32UserEnv::with_config(&LinuxUserConfig {
        host_fs: HostFsMode::SysrootReadWrite(root.clone()),
        allow_host_fs: true,
        policy: HostFsPolicy::Permitted,
    })
    .expect("rw");
    let (mut emu, shared, rep, exit) = run_pe(
        isa_x64_win(),
        rw_env,
        &Win32ExecRequest {
            image: &pe_bytes,
            argv: &["jail.exe"],
            envp: &[],
            base_override: None,
        },
    );
    assert_eq!(exit, EmuExit::SyscallExit(0));
    assert_eq!(shared.lock().expect("lock").stdout(), b"WIN32-DATA");
    assert_eq!(
        std::fs::read(root.join("out.txt")).expect("out"),
        b"WIN32-DATA"
    );
    let base = rep.image_base + u64::from(RVA_DATA);
    for idx in 0..3u64 {
        assert_eq!(rd(&mut emu, base + 0x100 + idx * 8, 8), u64::MAX);
    }
    assert_eq!(rd(&mut emu, base + 0x120, 8), 17);

    let info = emu.isa_info().clone();
    let ram = info.default_space;
    let mut nh = NtHarness::new(info);
    let bad_req = Win32ExecRequest {
        image: &pe_bytes,
        argv: &["c.exe"],
        envp: &[],
        base_override: Some(0x0000_7FFF_F200_0000),
    };
    let res = nh
        .env
        .load_pe_executable(&mut nh.cpu, &mut nh.mmu, &nh.info, &bad_req);
    assert!(matches!(res, Err(Win32LoadError::Map(_))));
    nh.mmu
        .map_range(Address::new(ram, 0x50_0000), 0x4000, PagePerm::RW)
        .expect("map");
    let (na, nf, np) = (
        SSN_NT_ALLOCATE_VIRTUAL_MEMORY,
        SSN_NT_FREE_VIRTUAL_MEMORY,
        SSN_NT_PROTECT_VIRTUAL_MEMORY,
    );
    let (ok, inv, nomem) = (STATUS_SUCCESS, STATUS_INVALID_PARAMETER, STATUS_NO_MEMORY);
    for (a, v) in [
        (0x50_1000, 0),
        (0x50_1008, 0x2000),
        (0x50_2028, 0x3000),
        (0x50_2030, 4),
    ] {
        nh.w8(a, v);
    }
    assert_eq!(nh.sys(na, 0, 0x50_1008), ok);
    assert_ne!(nh.r8(0x50_1000), 0);
    nh.w8(0x50_1008, u64::MAX);
    assert_eq!(nh.sys(nf, 0x50_1008, 0x8000), inv);
    nh.w8(0x50_1008, 0x2000);
    assert_eq!(nh.sys(nf, 0x50_1008, 0x8000), ok);
    for reserved in [0x0000_7FFF_F200_0000u64, 0x0000_7FFF_F100_0000] {
        nh.w8(0x50_1000, reserved);
        nh.w8(0x50_1008, 0x1000);
        assert_eq!(nh.sys(na, 0, 0x50_1008), nomem);
        assert_eq!(nh.sys(nf, 0x50_1008, 0x8000), inv);
        nh.w8(0x50_2028, 0x50_1020);
        assert_eq!(nh.sys(np, 0x50_1008, 4), inv);
    }
}

struct NtHarness {
    env: Win32UserEnv,
    cpu: CpuState,
    mmu: SoftMmu,
    info: IsaInfo,
}

impl NtHarness {
    fn new(info: IsaInfo) -> Self {
        let cpu = CpuState::new(&info);
        Self {
            env: Win32UserEnv::new(),
            cpu,
            mmu: SoftMmu::new(),
            info,
        }
    }
    fn w8(&mut self, a: u64, v: u64) {
        let ad = Address::new(self.info.default_space, a);
        self.mmu
            .write_int(ad, u128::from(v), 8, Endianness::Little)
            .expect("w");
    }
    fn r8(&mut self, a: u64) -> u64 {
        let ad = Address::new(self.info.default_space, a);
        self.mmu.read_int(ad, 8, Endianness::Little).expect("r") as u64
    }
    fn sys(&mut self, ssn: u32, r8: u64, r9: u64) -> u64 {
        let sp = self.info.default_space;
        let regs = [
            ("RSP", 0x50_2000u64),
            ("RAX", u64::from(ssn)),
            ("R10", u64::MAX),
            ("RDX", 0x50_1000),
            ("R8", r8),
            ("R9", r9),
        ];
        for (r, v) in regs {
            self.cpu.set_reg(&self.info, r, u128::from(v)).expect(r);
        }
        let ex = self.env.handle_syscall(
            &mut self.cpu,
            &mut self.mmu,
            &self.info,
            Address::new(sp, 0x1000),
            SyscallKind::Syscall,
            None,
        );
        assert_eq!(ex.expect("nt"), None);
        self.cpu.get_reg(&self.info, "RAX").expect("st") as u64
    }
}

#[test]
fn darwin_x86_64_macho_bsd_syscalls_mach_traps_carry_errno_and_dyld_exit() {
    let msg = b"hello darwin x64\n";
    let mut code = vec![0xb8];
    p32(&mut code, (SYSCALL_CLASS_UNIX | SYS_WRITE) as u32);
    code.extend_from_slice(&[0xbf, 1, 0, 0, 0, 0x48, 0xbe]);
    p64(&mut code, MACHO_DATA_VA);
    code.extend_from_slice(&[0xba, msg.len() as u8, 0, 0, 0, 0x0f, 0x05, 0xb8]);
    p32(&mut code, (SYSCALL_CLASS_UNIX | SYS_MMAP) as u32);
    code.extend_from_slice(&[
        0x31, 0xff, 0xbe, 0, 0x20, 0, 0, 0xba, 3, 0, 0, 0, 0x41, 0xba, 0x02, 0x10, 0, 0, 0x49,
        0xc7, 0xc0, 0xff, 0xff, 0xff, 0xff, 0x45, 0x31, 0xc9, 0x0f, 0x05, 0xc7, 0x00, 0xaa, 0x55,
        0, 0, 0x44, 0x8b, 0x20, 0x48, 0x89, 0xc7, 0xbe, 0, 0x20, 0, 0, 0xb8,
    ]);
    p32(&mut code, (SYSCALL_CLASS_UNIX | SYS_MUNMAP) as u32);
    code.extend_from_slice(&[0x0f, 0x05, 0xb8]);
    p32(&mut code, (SYSCALL_CLASS_UNIX | SYS_GETPID) as u32);
    code.extend_from_slice(&[0x0f, 0x05, 0x48, 0xbb]);
    p64(&mut code, MACHO_DATA_VA + 0x100);
    code.extend_from_slice(&[0x48, 0x89, 0x03, 0xb8]);
    p32(&mut code, (SYSCALL_CLASS_MACH | 3) as u32);
    code.extend_from_slice(&[0x0f, 0x05, 0x48, 0x89, 0x43, 8, 0xbf, 0xe7, 3, 0, 0, 0xb8]);
    p32(&mut code, (SYSCALL_CLASS_UNIX | SYS_CLOSE) as u32);
    code.extend_from_slice(&[
        0x0f, 0x05, 0x0f, 0x92, 0xc2, 0x88, 0x53, 0x10, 0x48, 0x89, 0x43, 0x18, 0xb8, 23, 0, 0, 0,
        0xc3,
    ]);

    let macho = build_macho64(false, true, &code, msg);
    assert!(is_macho_image(&macho));
    let req = DarwinExecRequest {
        image: &macho,
        argv: &["/app_x64", "arg1"],
        envp: &["LANG=C"],
    };
    let (mut emu, shared, rep, exit) = run_macho(isa_x64_mac(), DarwinUserEnv::new(), &req);
    assert_eq!(rep.dylinker_path.as_deref(), Some("/usr/lib/dyld"));
    assert!(rep.dyld_trampoline.is_some());
    assert_eq!(exit, EmuExit::SyscallExit(23));
    assert_eq!(shared.lock().expect("lock").stdout(), msg);
    assert_eq!(emu.get_reg("R12").expect("r12") as u32, 0x55aa);
    assert_eq!(rd(&mut emu, MACHO_DATA_VA + 0x100, 8), 1000);
    assert!(rd(&mut emu, MACHO_DATA_VA + 0x108, 8) > 0);
    assert_eq!(rd(&mut emu, MACHO_DATA_VA + 0x110, 1), 1);
    assert_eq!(rd(&mut emu, MACHO_DATA_VA + 0x118, 8), 9);
}

#[test]
fn darwin_arm64_macho_bsd_syscalls_mach_traps_carry_errno_and_fat_slice() {
    let msg = b"hello darwin arm64\n";
    let hex_insns = concat!(
        "d2880013 f2c00033 d2800020 aa1303e1 d2800262 d2800090 d4001001 d2800000 ",
        "d2840001 d2800062 d2820043 92800004 d2800005 d28018b0 d4001001 d2824689 ",
        "f9000009 f9400014 d2840001 d2800930 d4001001 d2800290 d4001001 aa0003f5 ",
        "92800050 d4001001 aa0003f6 d2807ce0 d28000d0 d4001001 aa0003f7 54000042 ",
        "d2800017 d53bd078 d28003e0 d2800030 d4001001",
    );
    let code: Vec<u8> = hex_insns
        .split_whitespace()
        .flat_map(|w| u32::from_str_radix(w, 16).expect("hex").to_le_bytes())
        .collect();
    let arm64_macho = build_macho64(true, false, &code, msg);
    let dummy_x64 = build_macho64(false, true, &[0xc3], b"");
    let fat = build_fat_macho(&[(0x0100_0007, &dummy_x64), (0x0100_000c, &arm64_macho)]);
    assert!(is_macho_image(&fat));

    let req = DarwinExecRequest {
        image: &fat,
        argv: &["/app_arm64"],
        envp: &["PATH=/usr/bin"],
    };
    let (mut emu, shared, rep, exit) = run_macho(isa_a64_mac(), DarwinUserEnv::new(), &req);
    assert_eq!(exit, EmuExit::SyscallExit(31));
    assert_eq!(shared.lock().expect("lock").stdout(), msg);
    assert_eq!(emu.get_reg("x20").expect("x20") as u64, 0x1234);
    assert_eq!(emu.get_reg("x21").expect("x21") as u64, 1000);
    assert!(emu.get_reg("x22").expect("x22") as u64 > 0);
    assert_eq!(emu.get_reg("x23").expect("x23") as u64, 9);
    assert_eq!(emu.get_reg("x24").expect("x24") as u64, rep.tls_addr);
    assert_eq!(rd(&mut emu, rep.commpage_addr + 0x1e, 2), 13);
}

struct DarwinSvcHarness {
    env: DarwinUserEnv,
    cpu: CpuState,
    mmu: SoftMmu,
    info: IsaInfo,
}

impl DarwinSvcHarness {
    fn new(root: PathBuf) -> Self {
        let isa = isa_a64_mac();
        let info = isa.info().clone();
        let ram = info.default_space;
        let cpu = CpuState::new(&info);
        let mut mmu = SoftMmu::new();
        mmu.map_range(Address::new(ram, 0x10_0000), 0x1_0000, PagePerm::RW)
            .expect("map");
        let mut env = DarwinUserEnv::with_config(&LinuxUserConfig {
            host_fs: HostFsMode::SysrootReadWrite(root),
            allow_host_fs: true,
            policy: HostFsPolicy::Permitted,
        })
        .expect("rw darwin");
        env.register_guest_file("/virt.txt", b"VIRTUAL".to_vec());
        Self {
            env,
            cpu,
            mmu,
            info,
        }
    }

    fn svc(&mut self, nr: u64, args: &[u64]) -> (Option<i32>, u64, u64) {
        self.cpu
            .set_reg(&self.info, "x16", u128::from(nr))
            .expect("x16");
        for (i, &v) in args.iter().enumerate() {
            self.cpu
                .set_reg(&self.info, &format!("x{i}"), u128::from(v))
                .expect("arg");
        }
        let ex = self
            .env
            .handle_syscall(
                &mut self.cpu,
                &mut self.mmu,
                &self.info,
                Address::new(self.info.default_space, 0x1000),
                SyscallKind::Svc(0x80),
                None,
            )
            .expect("svc");
        (
            ex,
            self.cpu.get_reg(&self.info, "x0").expect("x0") as u64,
            self.cpu.get_reg(&self.info, "CY").expect("cy") as u64,
        )
    }

    fn a(&self, va: u64) -> Address {
        Address::new(self.info.default_space, va)
    }
    fn trap(&mut self, nr: i64, args: &[u64]) -> u64 {
        self.svc(nr as u64, args).1
    }
    fn write(&mut self, va: u64, bytes: &[u8]) {
        self.mmu.write_bytes(self.a(va), bytes).expect("wb");
    }
    fn write_u64(&mut self, va: u64, v: u64) {
        let ad = self.a(va);
        self.mmu
            .write_int(ad, u128::from(v), 8, Endianness::Little)
            .expect("w64");
    }
    fn read_int(&mut self, va: u64, sz: usize) -> u64 {
        let ad = self.a(va);
        self.mmu.read_int(ad, sz, Endianness::Little).expect("ri") as u64
    }
    fn read_bytes(&mut self, va: u64, len: usize) -> Vec<u8> {
        let mut buf = vec![0u8; len];
        self.mmu.read_bytes(self.a(va), &mut buf).expect("rb");
        buf
    }
}

#[test]
fn darwin_all_bsd_syscalls_mach_traps_and_hostfs_jailing() {
    let tmp = TempDir::new("darwin-jail");
    let root = tmp.path().join("sysroot");
    std::fs::create_dir_all(&root).expect("mkdir");
    std::fs::write(root.join("data.txt"), b"DARWIN-FILE").expect("data.txt");
    let outside = tmp.path().join("outside.txt");
    std::fs::write(&outside, b"NOPE").expect("outside");
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(&outside, root.join("sym.txt")).expect("symlink");
        std::os::unix::fs::symlink(root.join("data.txt"), root.join("in_sym.txt")).expect("in_sym");
    }

    let denied = DarwinUserEnv::with_config(&LinuxUserConfig {
        host_fs: HostFsMode::SysrootReadOnly(root.clone()),
        allow_host_fs: true,
        policy: HostFsPolicy::DeniedBySandbox,
    });
    assert_eq!(denied.unwrap_err(), LinuxUserConfigError::DeniedBySandbox);

    let mut h = DarwinSvcHarness::new(root);
    assert_eq!(h.svc(SYS_GETPID, &[]), (None, 1000, 0));
    assert_eq!(h.svc(SYS_GETUID, &[]), (None, 1000, 0));
    assert_eq!(h.svc(SYS_GETEUID, &[]), (None, 1000, 0));
    assert_eq!(h.svc(SYS_ISSETUGID, &[]), (None, 0, 0));
    assert_eq!(h.svc(SYS_IOCTL, &[1, 0, 0]).2, 1);
    if let Ok(nzcv) = h.cpu.get_reg(&h.info, "nzcv") {
        assert_ne!((nzcv as u64) & (1 << 29), 0);
    }
    assert_eq!(h.svc(SYS_BSDTHREAD_REGISTER, &[0, 0, 0]).2, 0);
    if let Ok(nzcv) = h.cpu.get_reg(&h.info, "nzcv") {
        assert_eq!((nzcv as u64) & (1 << 29), 0);
    }
    assert_eq!(h.svc(SYS_CSOPS, &[0, 0, 0x10_0100, 4]).2, 0);
    assert_eq!(h.read_int(0x10_0100, 4), 1);
    assert_eq!(h.svc(SYS_GETTIMEOFDAY, &[0x10_0120, 0]).2, 0);
    assert_eq!(h.svc(SYS_GETENTROPY, &[0x10_0140, 16]).2, 0);
    assert_eq!(h.svc(SYS_GETENTROPY, &[0x10_0140, 257]), (None, 5, 1));

    h.write(0x10_0200, &[1, 0, 0, 0, 1, 0, 0, 0]);
    h.write_u64(0x10_0210, 64);
    assert_eq!(
        h.svc(SYS_SYSCTL, &[0x10_0200, 2, 0x10_0220, 0x10_0210, 0, 0])
            .2,
        0
    );
    assert_eq!(h.read_bytes(0x10_0220, 7), b"Darwin\0");

    h.write(0x10_0280, b"hw.machine\0");
    h.write_u64(0x10_0210, 64);
    assert_eq!(
        h.svc(
            SYS_SYSCTLBYNAME,
            &[0x10_0280, 10, 0x10_02a0, 0x10_0210, 0, 0]
        )
        .2,
        0
    );
    assert_eq!(h.read_bytes(0x10_02a0, 6), b"arm64\0");

    assert_eq!(
        h.trap(MACH_TRAP_TASK_SELF, &[]),
        u64::from(MACH_TASK_SELF_PORT)
    );
    assert_eq!(
        h.trap(MACH_TRAP_THREAD_SELF, &[]),
        u64::from(MACH_THREAD_SELF_PORT)
    );
    assert_eq!(
        h.trap(MACH_TRAP_HOST_SELF, &[]),
        u64::from(MACH_HOST_SELF_PORT)
    );
    assert_ne!(h.trap(MACH_TRAP_REPLY_PORT, &[]), 0);
    assert!(h.trap(MACH_TRAP_ABSOLUTE_TIME, &[]) > 0);
    assert!(h.svc(ARM64_FASTTRAP_MACH_ABSOLUTE_TIME, &[]).1 > 0);
    h.write_u64(0x10_0300, 0);
    let tp = u64::from(MACH_TASK_SELF_PORT);
    assert_eq!(
        h.trap(MACH_TRAP_VM_ALLOCATE, &[tp, 0x10_0300, 0x2000, 1]),
        KERN_SUCCESS
    );
    let vm_va = h.read_int(0x10_0300, 8);
    assert_ne!(vm_va, 0);
    assert_eq!(
        h.trap(MACH_TRAP_VM_DEALLOCATE, &[tp, vm_va, 0x2000]),
        KERN_SUCCESS
    );
    h.write(0x10_0380, &[0u8; 56]);
    h.write(0x10_0380 + 20, &4801u32.to_le_bytes());
    h.write_u64(0x10_0380 + 32, 0x10_0001);
    h.write_u64(0x10_0380 + 40, u64::MAX);
    assert_eq!(
        h.trap(MACH_TRAP_MACH_MSG, &[0x10_0380, 0, 48, 36]),
        KERN_SUCCESS
    );
    assert_eq!(h.read_int(0x10_0380 + 32, 4), KERN_INVALID_ARGUMENT);

    h.write(0x10_0400, b"/sym.txt\0");
    assert_eq!(h.svc(SYS_OPEN, &[0x10_0400, 0, 0]).2, 1);
    #[cfg(unix)]
    {
        h.write(0x10_0410, b"/in_sym.txt\0");
        assert_eq!(h.svc(SYS_OPEN, &[0x10_0410, 0x0100, 0]), (None, 62, 1));
    }
    h.write(0x10_0420, b"/data.txt\0");
    assert_eq!(h.svc(SYS_OPEN, &[0x10_0420, 0x0a00, 0o644]), (None, 17, 1));
    assert_eq!(h.svc(SYS_ACCESS, &[0x10_0420, 4]).2, 0);
    assert_eq!(h.svc(SYS_STAT64, &[0x10_0420, 0x10_0500]).2, 0);
    assert_eq!(h.read_int(0x10_0500 + 96, 8), 11);

    let (_, fd, cy) = h.svc(SYS_OPEN_NOCANCEL, &[0x10_0420, 0, 0]);
    assert_eq!(cy, 0);
    let max_fd = u64::from(i32::MAX as u32);
    assert_eq!(h.svc(SYS_FCNTL, &[fd, 0, max_fd]), (None, max_fd, 0));
    assert_eq!(h.svc(SYS_FCNTL, &[fd, 0, max_fd]), (None, 24, 1));
    assert_eq!(h.svc(SYS_FCNTL, &[fd, 0, (-1i64) as u64]), (None, 22, 1));
    assert_eq!(h.svc(SYS_CLOSE, &[max_fd]).2, 0);
    assert_eq!(h.svc(SYS_FSTAT64, &[fd, 0x10_0600]).2, 0);
    assert_eq!(h.svc(SYS_FCNTL, &[fd, 2, 1]).2, 0);
    assert_eq!(h.svc(SYS_FCNTL, &[fd, 1, 0]), (None, 1, 0));
    assert_eq!(h.svc(SYS_LSEEK, &[fd, 7, 0]), (None, 7, 0));
    assert_eq!(h.svc(SYS_READ_NOCANCEL, &[fd, 0x10_0700, 4]), (None, 4, 0));
    assert_eq!(h.read_bytes(0x10_0700, 4), b"FILE");
    assert_eq!(h.svc(SYS_CLOSE_NOCANCEL, &[fd]).2, 0);
    assert_eq!(h.svc(SYS_WRITE_NOCANCEL, &[1, 0x10_0700, 4]), (None, 4, 0));
    assert_eq!(h.env.stdout(), b"FILE");
    assert_eq!(h.svc(SYS_MPROTECT, &[0x10_0000, 0x1000, 3]).2, 0);
    assert_eq!(h.svc(SYS_READ, &[0, 0x10_0700, 4]), (None, 0, 0));
    assert_eq!(h.svc(SYS_EXIT, &[0]).0, Some(0));

    let mut bad_fat64 = vec![0u8; 40];
    bad_fat64[0..4].copy_from_slice(&0xcafe_babfu32.to_be_bytes());
    bad_fat64[4..8].copy_from_slice(&1u32.to_be_bytes());
    bad_fat64[8..12].copy_from_slice(&0x0100_000cu32.to_be_bytes());
    bad_fat64[16..24].copy_from_slice(&u64::MAX.to_be_bytes());
    bad_fat64[24..32].copy_from_slice(&16u64.to_be_bytes());
    let req = DarwinExecRequest {
        image: &bad_fat64,
        argv: &["x"],
        envp: &[],
    };
    assert!(matches!(
        DarwinUserEnv::new().load_macho_executable(&mut h.cpu, &mut h.mmu, &h.info, &req),
        Err(DarwinLoadError::InvalidMachO(_))
    ));
}

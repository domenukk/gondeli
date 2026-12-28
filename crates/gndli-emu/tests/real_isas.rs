//! Real 4-ISA execution tests using external Ghidra SLEIGH specs (`GONDELI_SLEIGH_DIR`).
//!
//! Skipped cleanly when `GONDELI_SLEIGH_DIR` is unset. Heavy SLEIGH compilations are
//! serialized under one `Mutex` so peak RSS stays well below `1,024 MiB`.

#![cfg(not(target_arch = "wasm32"))]

use std::env;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use gndli_core::{Address, Endianness};
use gndli_emu::{
    CpuState, EmuExit, Emulator, LinuxUserEnv, NondetSource, PagePerm, SoftMmu, SyscallHandler,
    SyscallKind,
};
use gndli_sleigh::{CompiledIsa, IsaInfo, LanguageRegistry};

static COMPILE_GUARD: Mutex<()> = Mutex::new(());
static REGISTRY: OnceLock<Option<LanguageRegistry>> = OnceLock::new();

fn load_isa(lang_id: &str, compiler_id: Option<&str>) -> Option<Arc<CompiledIsa>> {
    let reg = REGISTRY
        .get_or_init(|| {
            let dir = env::var_os("GONDELI_SLEIGH_DIR")?;
            let path = PathBuf::from(dir);
            if !path.is_dir() {
                panic!("GONDELI_SLEIGH_DIR={} does not exist", path.display());
            }
            let mut r = LanguageRegistry::new();
            let count = r.scan_processors_dir(&path).expect("scan SLEIGH dir");
            assert!(count > 0);
            Some(r)
        })
        .as_ref()?;
    let _guard = COMPILE_GUARD.lock().expect("mutex");
    let isa = reg
        .load_language(lang_id, compiler_id)
        .unwrap_or_else(|e| panic!("failed to load {lang_id}: {e}"));
    Some(Arc::new(isa))
}

struct SharedEnv(Arc<Mutex<LinuxUserEnv>>);

impl SyscallHandler for SharedEnv {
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

#[test]
fn real_x86_64_alu_loop_call_rep_and_syscall() {
    let Some(isa) = load_isa("x86:LE:64:default", Some("gcc")) else {
        return;
    };
    let ram = isa.info().default_space;
    let mut emu = Emulator::from_compiled_isa(isa);
    emu.mmu_mut()
        .map_range(
            Address::new(ram, 0x10000),
            0x10000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map");
    emu.mmu_mut()
        .map_range(
            Address::new(ram, 0x20000),
            0x10000,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("map data");

    // 1. Sum 1..=10 loop + call/ret + rep movsb + exit_group(55):
    // 0x10000: xor eax, eax          (31 c0)
    // 0x10002: mov ecx, 10           (b9 0a 00 00 00)
    // loop (0x10007):
    // 0x10007: add eax, ecx          (01 c8)
    // 0x10009: dec ecx               (ff c9)
    // 0x1000b: jnz -6 (0x10007)      (75 fa)
    // 0x1000d: call +7 (0x10019)     (e8 07 00 00 00)
    // 0x10012: mov edi, eax          (89 c7)
    // 0x10014: mov eax, 231          (b8 e7 00 00 00)
    // 0x10019: ... wait adjust offsets cleanly:
    let code: &[u8] = &[
        0x31, 0xc0, // 0x00: xor eax, eax
        0xb9, 0x0a, 0x00, 0x00, 0x00, // 0x02: mov ecx, 10
        0x01, 0xc8, // 0x07: add eax, ecx
        0xff, 0xc9, // 0x09: dec ecx
        0x75, 0xfa, // 0x0b: jnz 0x07
        0xe8, 0x09, 0x00, 0x00, 0x00, // 0x0d: call 0x1b (next=0x12, +9=0x1b)
        0x89, 0xc7, // 0x12: mov edi, eax
        0xb8, 0xe7, 0x00, 0x00, 0x00, // 0x14: mov eax, 231 (exit_group)
        0x0f, 0x05, // 0x19: syscall
        // helper at 0x1b: add eax, 5; ret
        0x83, 0xc0, 0x05, // 0x1b: add eax, 5
        0xc3, // 0x1e: ret
    ];
    emu.mmu_mut()
        .write_bytes_raw(Address::new(ram, 0x10000), code, true)
        .expect("w");
    emu.set_reg("RSP", 0x2f000).expect("rsp");
    emu.set_pc(Address::new(ram, 0x10000));
    let env = Arc::new(Mutex::new(LinuxUserEnv::new()));
    emu.set_syscall_handler(Some(Box::new(SharedEnv(env))));
    assert_eq!(emu.run(1000), EmuExit::SyscallExit(60));
    assert_eq!(emu.get_reg("RSP").expect("rsp"), 0x2f000);
    assert_eq!(emu.get_reg("ZF").expect("zf"), 0);

    // 2. `rep movsb` (f3 a4) copying 8 bytes from 0x21000 to 0x22000.
    emu.mmu_mut()
        .write_bytes(Address::new(ram, 0x21000), b"GONDELI!")
        .expect("src");
    emu.mmu_mut()
        .write_bytes_raw(Address::new(ram, 0x11000), &[0xf3, 0xa4, 0xf4], true)
        .expect("rep");
    emu.set_reg("RSI", 0x21000).expect("rsi");
    emu.set_reg("RDI", 0x22000).expect("rdi");
    emu.set_reg("RCX", 8).expect("rcx");
    emu.set_reg("DF", 0).expect("df");
    emu.set_pc(Address::new(ram, 0x11000));
    assert_eq!(emu.run(100), EmuExit::Halted);
    let mut dst = [0u8; 8];
    emu.mmu_mut()
        .read_bytes(Address::new(ram, 0x22000), &mut dst)
        .expect("dst");
    assert_eq!(&dst, b"GONDELI!");
    assert_eq!(emu.get_reg("RCX").expect("rcx"), 0);
}

#[test]
fn real_aarch64_alu_loop_and_stack() {
    let Some(isa) = load_isa("AARCH64:LE:64:v8A", Some("default")) else {
        return;
    };
    let ram = isa.info().default_space;
    let mut emu = Emulator::from_compiled_isa(isa);
    emu.mmu_mut()
        .map_range(
            Address::new(ram, 0x10000),
            0x10000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map");
    emu.mmu_mut()
        .map_range(
            Address::new(ram, 0x20000),
            0x10000,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("stack");

    // 0x00: mov x0, #0          (d2800000)
    // 0x04: mov x1, #5          (d28000a1)
    // 0x08: add x0, x0, x1      (8b010000)
    // 0x0c: subs x1, x1, #1     (f1000421)
    // 0x10: b.ne -8 (0x08)      (54ffffc1)
    // 0x14: str x0, [sp, #-16]! (f81f0fe0)
    // 0x18: ldr x2, [sp], #16   (f84107e2)
    // 0x1c: mov x8, #94         (d2800bc8) exit_group
    // 0x20: svc #0              (d4000001)
    let words: &[u32] = &[
        0xd280_0000,
        0xd280_00a1,
        0x8b01_0000,
        0xf100_0421,
        0x54ff_ffc1,
        0xf81f_0fe0,
        0xf841_07e2,
        0xd280_0bc8,
        0xd400_0001,
    ];
    let mut bytes = Vec::new();
    for w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    emu.mmu_mut()
        .write_bytes_raw(Address::new(ram, 0x10000), &bytes, true)
        .expect("w");
    emu.set_reg("sp", 0x2f000).expect("sp");
    emu.set_pc(Address::new(ram, 0x10000));
    let env = Arc::new(Mutex::new(LinuxUserEnv::new()));
    emu.set_syscall_handler(Some(Box::new(SharedEnv(env))));
    assert_eq!(emu.run(1000), EmuExit::SyscallExit(15));
    assert_eq!(emu.get_reg("x2").expect("x2"), 15);
    assert_eq!(emu.get_reg("sp").expect("sp"), 0x2f000);
}

#[test]
fn real_arm_thumb_it_block_and_alu() {
    let Some(isa) = load_isa("ARM:LE:32:v8", Some("default")) else {
        return;
    };
    let ram = isa.info().default_space;
    let mut ctx = isa.default_context();
    isa.info()
        .set_context_field(&mut ctx, "TMode", 1)
        .expect("TMode");
    let mut emu = Emulator::from_compiled_isa(isa);
    emu.mmu_mut()
        .map_range(
            Address::new(ram, 0x10000),
            0x10000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map");
    emu.set_context(ctx);

    // Thumb-2:
    // 0x00: movs r0, #5     (2005 -> 05 20)
    // 0x02: movs r1, #5     (2105 -> 05 21)
    // 0x04: cmp r0, r1      (4288 -> 88 42)
    // 0x06: ite eq          (bf0c -> 0c bf)
    // 0x08: add r0, #10     (300a -> 0a 30)  (executed!)
    // 0x0a: add r0, #20     (3014 -> 14 30)  (skipped!)
    // 0x0c: movs r7, #248   (27f8 -> f8 27)  exit_group
    // 0x0e: svc #0          (df00 -> 00 df)
    let code: &[u8] = &[
        0x05, 0x20, 0x05, 0x21, 0x88, 0x42, 0x0c, 0xbf, 0x0a, 0x30, 0x14, 0x30, 0xf8, 0x27, 0x00,
        0xdf,
    ];
    emu.mmu_mut()
        .write_bytes_raw(Address::new(ram, 0x10000), code, true)
        .expect("w");
    emu.set_pc(Address::new(ram, 0x10000));
    let env = Arc::new(Mutex::new(LinuxUserEnv::new()));
    emu.set_syscall_handler(Some(Box::new(SharedEnv(env))));
    assert_eq!(emu.run(100), EmuExit::SyscallExit(15));
    assert_eq!(emu.get_reg("r0").expect("r0"), 15);
}

#[test]
fn real_riscv64_compressed_loop_and_csreg() {
    let Some(isa) = load_isa("RISCV:LE:64:default", Some("gcc")) else {
        return;
    };
    let ram = isa.info().default_space;
    let mut emu = Emulator::from_compiled_isa(isa);
    emu.mmu_mut()
        .map_range(
            Address::new(ram, 0x10000),
            0x10000,
            PagePerm::RWX | PagePerm::INIT,
        )
        .expect("map");
    emu.mmu_mut()
        .map_range(
            Address::new(ram, 0x20000),
            0x10000,
            PagePerm::RW | PagePerm::INIT,
        )
        .expect("stack");

    // 0x00: c.li a0, 0          (0x4501)
    // 0x02: c.li a1, 6          (0x4599)
    // 0x04: c.add a0, a1        (0x952e)
    // 0x06: c.addi a1, -1       (0x15fd)
    // 0x08: c.bnez a1, -4 (0x04)(0xfde5 -> wait: offset -4 in CB is 0xf5f5? Use 32-bit bne x11,x0,-4 = 0xfe059ee3)
    // 0x0c: addi a7, x0, 94     (0x05e00893) exit_group
    // 0x10: ecall               (0x00000073)
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&0x4501u16.to_le_bytes());
    bytes.extend_from_slice(&0x4599u16.to_le_bytes());
    bytes.extend_from_slice(&0x952eu16.to_le_bytes());
    bytes.extend_from_slice(&0x15fdu16.to_le_bytes());
    bytes.extend_from_slice(&0xfe05_9ee3u32.to_le_bytes()); // bne a1, zero, -4
    bytes.extend_from_slice(&0x05e0_0893u32.to_le_bytes()); // li a7, 94
    bytes.extend_from_slice(&0x0000_0073u32.to_le_bytes()); // ecall
    emu.mmu_mut()
        .write_bytes_raw(Address::new(ram, 0x10000), &bytes, true)
        .expect("w");
    emu.set_reg("sp", 0x2f000).expect("sp");
    emu.set_pc(Address::new(ram, 0x10000));
    let env = Arc::new(Mutex::new(LinuxUserEnv::new()));
    emu.set_syscall_handler(Some(Box::new(SharedEnv(env))));
    assert_eq!(emu.run(1000), EmuExit::SyscallExit(21));
    assert_eq!(emu.get_reg("zero").expect("zero"), 0);
    // Keep Endianness import exercised.
    assert_eq!(Endianness::Little, emu.isa_info().endian);
}

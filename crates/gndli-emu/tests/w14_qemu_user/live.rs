// SPDX-License-Identifier: MIT OR Apache-2.0
//! (d) Live dynamically linked `x86_64` glibc program executed through its real `ld.so`.

use super::*;

// ---------------------------------------------------------------------------------------------
// (d) live dynamically linked x86_64 glibc program through its real ld.so
// ---------------------------------------------------------------------------------------------

const HELLO_C: &str = r#"#include <stdio.h>
#include <string.h>
int main(int argc, char **argv) {
    printf("hello %d %s\n", argc, argc > 1 ? argv[1] : "-");
    return (int)strlen(argv[0]) > 0 ? 7 : 1;
}
"#;

/// Host directories searched for the glibc `libc.so.6` copied into the staged sysroot.
const LIBC_CANDIDATES: &[&str] = &[
    "/lib/x86_64-linux-gnu/libc.so.6",
    "/usr/lib/x86_64-linux-gnu/libc.so.6",
    "/lib64/libc.so.6",
    "/usr/lib64/libc.so.6",
];

/// Guest directories where the staged sysroot exposes `libc.so.6` (`ld.so` trusted dirs).
const LIBC_GUEST_DIRS: &[&str] = &["lib/x86_64-linux-gnu", "usr/lib/x86_64-linux-gnu", "lib64"];

/// Instruction budget for the live dynamic run (`ld.so` relocation + `printf`).
const LIVE_MAX_INSNS: u64 = 200_000_000;

fn load_x86_64_isa() -> Option<Arc<CompiledIsa>> {
    static ISA: OnceLock<Option<Arc<CompiledIsa>>> = OnceLock::new();
    ISA.get_or_init(|| {
        let dir = ["GONDELI_GHIDRA_SLA_DIR", "GONDELI_SLEIGH_DIR"]
            .iter()
            .find_map(std::env::var_os)
            .map(PathBuf::from)?;
        if !dir.is_dir() {
            return None;
        }
        let mut reg = gndli_sleigh::LanguageRegistry::new();
        let count = reg.scan_processors_dir(&dir).expect("scan SLEIGH dir");
        assert!(count > 0, "no SLEIGH languages under {}", dir.display());
        let isa = reg
            .load_language("x86:LE:64:default", Some("gcc"))
            .expect("compile x86-64 SLEIGH");
        Some(Arc::new(isa))
    })
    .clone()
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
            .expect("env lock")
            .handle_syscall(cpu, mmu, isa, addr, kind, nondet)
    }
}

/// Copy `host` into `sysroot` at guest path `guest_rel` (relative, `/`-separated).
fn stage(sysroot: &Path, guest_rel: &str, host: &Path) {
    let dst = guest_rel
        .split('/')
        .filter(|c| !c.is_empty())
        .fold(sysroot.to_path_buf(), |acc, c| acc.join(c));
    std::fs::create_dir_all(dst.parent().expect("parent")).expect("mkdir staged dir");
    std::fs::copy(host, &dst).expect("stage file");
}

#[test]
fn live_dynamic_x86_64_glibc_runs_through_ld_so() {
    let Some(isa) = load_x86_64_isa() else {
        return;
    };
    let tmp = TempDir::new("live");
    let src = tmp.path().join("hello.c");
    let exe = tmp.path().join("hello");
    std::fs::write(&src, HELLO_C).expect("write hello.c");
    let compiled = std::process::Command::new("cc")
        .arg("-O1")
        .arg("-o")
        .arg(&exe)
        .arg(&src)
        .status();
    if !compiled.is_ok_and(|s| s.success()) {
        return;
    }
    let image = std::fs::read(&exe).expect("read hello");
    let info = ElfAuxvInfo::parse(&image).expect("parse hello");
    if info.machine != 62 || !info.has_interp {
        return;
    }
    let interp_guest = String::from_utf8(info.interp_path(&image).expect("PT_INTERP").to_vec())
        .expect("utf8 interp");
    let Ok(interp_host) = std::fs::canonicalize(&interp_guest) else {
        return;
    };
    let Some(libc_host) =
        LIBC_CANDIDATES
            .iter()
            .map(Path::new)
            .find_map(|p| match std::fs::canonicalize(p) {
                Ok(real) => Some(real),
                Err(err) => {
                    assert!(!err.to_string().is_empty());
                    None
                }
            })
    else {
        return;
    };
    let sysroot = tmp.path().join("sysroot");
    stage(&sysroot, &interp_guest, &interp_host);
    for dir in LIBC_GUEST_DIRS {
        stage(&sysroot, &format!("{dir}/libc.so.6"), &libc_host);
    }

    let config = LinuxUserConfig {
        host_fs: HostFsMode::SysrootReadOnly(sysroot.clone()),
        allow_host_fs: true,
        policy: HostFsPolicy::Permitted,
    };
    let mut env = LinuxUserEnv::with_config(&config).expect("sysroot config");
    let streamed = Arc::new(Mutex::new(Vec::new()));
    env.set_stdout_sink(Some(Arc::new(Mutex::new(RecordingSink(Arc::clone(
        &streamed,
    ))))));

    let mut emu = Emulator::from_compiled_isa(isa);
    let isa_info = emu.isa_info().clone();
    let mut cpu = emu.cpu().clone();
    let report = env
        .load_elf_executable(
            &mut cpu,
            emu.mmu_mut(),
            &isa_info,
            &ElfExecRequest {
                image: &image,
                argv: &["/hello", "world"],
                // Lazy PLT resolution (`_dl_runtime_resolve_fxsave`) is exercised directly without
                // `LD_BIND_NOW=1` via stock `DefaultUserOpHandler` (`AuthenticAMD` + `FXSAVE`/`FXRSTOR`).
                envp: &[],
            },
        )
        .expect("load dynamic hello");
    assert_eq!(report.interp_path.as_deref(), Some(interp_guest.as_str()));
    let pc = cpu.pc;
    *emu.cpu_mut() = cpu;
    emu.set_pc(pc);
    let shared = Arc::new(Mutex::new(env));
    emu.set_syscall_handler(Some(Box::new(SharedEnv(Arc::clone(&shared)))));
    let exit = emu.run(LIVE_MAX_INSNS);
    let env = shared.lock().expect("env lock");
    let stdout = String::from_utf8_lossy(env.stdout()).into_owned();
    let stderr = String::from_utf8_lossy(env.stderr()).into_owned();
    assert_eq!(
        exit,
        EmuExit::SyscallExit(7),
        "exit={exit} pc={:#x} stdout={stdout:?} stderr={stderr:?}",
        emu.pc().offset
    );
    assert_eq!(stdout, "hello 2 world\n");
    assert!(stderr.is_empty(), "stderr: {stderr}");
    assert_eq!(*streamed.lock().expect("sink lock"), env.stdout());
}

#[test]
fn real_x86_64_fxsave_fxrstor_64_instructions_roundtrip() {
    let Some(isa) = load_x86_64_isa() else {
        return;
    };
    let mut emu = Emulator::from_compiled_isa(isa);
    let space = emu.isa_info().default_space;
    let code_addr = 0x1000u64;
    let buf_addr = 0x2000u64;
    emu.mmu_mut()
        .map_range(Address::new(space, code_addr), 0x1000, PagePerm::RWX)
        .expect("map code");
    emu.mmu_mut()
        .map_range(Address::new(space, buf_addr), 0x1000, PagePerm::RW)
        .expect("map buf");
    // fxsave [rdi] (0f ae 07); pxor xmm0, xmm0 (66 0f ef c0); fxrstor [rdi] (0f ae 0f);
    // fxsave64 [rdi] (48 0f ae 07); pxor xmm15, xmm15 (66 45 0f ef ff); fxrstor64 [rdi] (48 0f ae 0f); hlt (f4)
    let code = [
        0x0f, 0xae, 0x07, 0x66, 0x0f, 0xef, 0xc0, 0x0f, 0xae, 0x0f, 0x48, 0x0f, 0xae, 0x07, 0x66,
        0x45, 0x0f, 0xef, 0xff, 0x48, 0x0f, 0xae, 0x0f, 0xf4,
    ];
    emu.mmu_mut()
        .write_bytes(Address::new(space, code_addr), &code)
        .expect("write code");
    emu.set_reg("RDI", u128::from(buf_addr)).expect("set rdi");
    emu.set_reg("XMM0", 0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10)
        .expect("set xmm0");
    emu.set_reg("XMM15", 0xf1e2_d3c4_b5a6_9788_796a_5b4c_3d2e_1f00)
        .expect("set xmm15");
    emu.set_pc(Address::new(space, code_addr));
    let exit = emu.run(32);
    assert_eq!(exit, EmuExit::Halted, "exit={exit}");
    assert_eq!(
        emu.cpu().get_reg(emu.isa_info(), "XMM0").expect("xmm0"),
        0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10
    );
    assert_eq!(
        emu.cpu().get_reg(emu.isa_info(), "XMM15").expect("xmm15"),
        0xf1e2_d3c4_b5a6_9788_796a_5b4c_3d2e_1f00
    );
}

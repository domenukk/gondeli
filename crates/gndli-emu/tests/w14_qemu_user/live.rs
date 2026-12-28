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

/// `CPUID` leaf-0 userop emitted by Ghidra's `ia.sinc`.
const CPUID_LEAF0_OP: &str = "cpuid_basic_info";
/// Offset of `EBX` inside the `[EAX, EBX, EDX, ECX]` block a `cpuid_*` userop points at.
const CPUID_VENDOR_OFF: u64 = 4;
/// Vendor string laid out as `EBX`, `EDX`, `ECX`.
const CPUID_VENDOR_AMD: &[u8; 12] = b"AuthenticAMD";

/// Test CPU model: delegates every userop to [`DefaultUserOpHandler`] but brands `CPUID`
/// leaf 0 as an AMD part. glibc only reads `CPUID` leaf 1 for known vendors, so with the
/// stock clean-room vendor string it sees no SSE2 at all and `ld.so` refuses the host
/// `libc.so.6` (`x86-64-baseline` ISA marker): "CPU ISA level is lower than required".
struct AmdBrandedCpu(DefaultUserOpHandler);

impl UserOpHandler for AmdBrandedCpu {
    fn handle(
        &mut self,
        user_op: UserOpId,
        name: &str,
        args: &[Value],
        out_size: Option<u8>,
        ctx: &mut UserOpContext<'_>,
    ) -> Result<UserOpOutcome, EmuExit> {
        let outcome = self.0.handle(user_op, name, args, out_size, ctx)?;
        if name == CPUID_LEAF0_OP
            && let UserOpOutcome::Continue(Some(ptr)) = &outcome
        {
            let at = Address::new(ctx.isa.default_space, ptr.as_u64() + CPUID_VENDOR_OFF);
            ctx.mmu
                .write_bytes_raw(at, CPUID_VENDOR_AMD, true)
                .map_err(|f| f.into_emu_exit())?;
        }
        Ok(outcome)
    }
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
    emu.set_user_op_handler(Box::new(AmdBrandedCpu(DefaultUserOpHandler)));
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
                // Eager binding: lazy PLT resolution runs `_dl_runtime_resolve_fxsave`, whose
                // `FXSAVE`/`FXRSTOR` userops the default handler does not model.
                envp: &["LD_BIND_NOW=1"],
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

//! Minimal CLI runner for `gndli-emu` (raw hex/binary or static ELF -> JSON summary).
//!
//! Supports `--batch <jsonl>` to execute many instruction/input vectors against a single
//! loaded `CompiledIsa` without recompiling SLEIGH per vector, plus `--isa-cache-dir` to
//! persist serialized `CompiledIsa` blobs across invocations.

#![forbid(unsafe_code)]

#[cfg(target_arch = "wasm32")]
fn main() -> Result<(), String> {
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> Result<(), String> {
    host::run().map_err(|msg| format!("emu_run error: {msg}"))
}

#[cfg(not(target_arch = "wasm32"))]
mod host {
    use std::collections::BTreeMap;
    use std::env;
    use std::fs;
    use std::io::{self, BufRead};
    use std::path::{Path, PathBuf};
    use std::sync::{Arc, Mutex};

    use gndli_core::{Address, AddressSpaceId, ArchId, Perms};
    use gndli_emu::{
        DEFAULT_STACK_TOP, ElfAuxvInfo, EmuExit, Emulator, EmulatorConfig, LinuxUserEnv,
        NondetSource, PagePerm, SyscallHandler, SyscallKind,
    };
    use gndli_loader::{LoadOptions, load_bytes};
    use gndli_sleigh::{CompiledIsa, IsaInfo, LanguageRegistry};
    use serde::{Deserialize, Serialize};

    struct SharedLinuxEnv(Arc<Mutex<LinuxUserEnv>>);

    impl SyscallHandler for SharedLinuxEnv {
        fn handle_syscall(
            &mut self,
            cpu: &mut gndli_emu::CpuState,
            mmu: &mut gndli_emu::SoftMmu,
            isa: &IsaInfo,
            addr: Address,
            kind: SyscallKind,
            nondet: Option<&mut dyn NondetSource>,
        ) -> Result<Option<i32>, EmuExit> {
            let mut guard = self
                .0
                .lock()
                .map_err(|_| EmuExit::HostTrap("LinuxUserEnv mutex poisoned".to_string()))?;
            guard.handle_syscall(cpu, mmu, isa, addr, kind, nondet)
        }
    }

    #[derive(Default)]
    struct Args {
        arch: Option<String>,
        sleigh_dir: Option<PathBuf>,
        isa_cache_dir: Option<PathBuf>,
        hex: Option<String>,
        bin: Option<PathBuf>,
        elf: Option<PathBuf>,
        batch: Option<PathBuf>,
        base: u64,
        entry: Option<u64>,
        max_insns: u64,
        regs: Vec<(String, u128)>,
        dump_regs: Vec<String>,
        stdin_hex: Option<String>,
        argv: Vec<String>,
        envp: Vec<String>,
        exec_images: Vec<(String, PathBuf)>,
    }

    #[derive(Deserialize)]
    struct BatchCase {
        #[serde(default)]
        id: String,
        hex: String,
        #[serde(default = "default_base")]
        base: u64,
        #[serde(default)]
        entry: Option<u64>,
        #[serde(default = "default_max_insns")]
        max_insns: u64,
        #[serde(default)]
        regs: BTreeMap<String, String>,
        #[serde(default)]
        dump_regs: Vec<String>,
        #[serde(default)]
        mem: Vec<MemInit>,
        #[serde(default)]
        thumb: bool,
        #[serde(default)]
        stop_at: Vec<u64>,
        #[serde(default)]
        dump_mem: Vec<MemDumpReq>,
    }

    #[derive(Deserialize)]
    struct MemInit {
        addr: u64,
        hex: String,
    }

    #[derive(Deserialize)]
    struct MemDumpReq {
        addr: u64,
        len: usize,
    }

    #[derive(Serialize)]
    struct MemDumpOut {
        addr: String,
        hex: String,
    }

    #[derive(Serialize)]
    struct RunOutput {
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        exit: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        exit_code: Option<i32>,
        icount: u64,
        pc: String,
        regs: BTreeMap<String, String>,
        flags: BTreeMap<String, String>,
        #[serde(skip_serializing_if = "Vec::is_empty")]
        mem_dumps: Vec<MemDumpOut>,
        stdout_hex: String,
        stderr_hex: String,
        stdout: String,
    }

    fn default_base() -> u64 {
        0x10000
    }

    fn default_max_insns() -> u64 {
        1_000_000
    }

    pub fn run() -> Result<(), String> {
        let args = parse_args()?;
        let sleigh_dir = args
            .sleigh_dir
            .clone()
            .or_else(|| env::var_os("GONDELI_SLEIGH_DIR").map(PathBuf::from))
            .ok_or_else(|| "specify --sleigh-dir or set GONDELI_SLEIGH_DIR".to_string())?;

        if let Some(elf_path) = &args.elf {
            return run_elf(elf_path, &args, &sleigh_dir);
        }

        let arch_str = args
            .arch
            .as_deref()
            .ok_or_else(|| "specify --arch (x86_64|aarch64|arm|thumb|riscv64)".to_string())?;
        let is_thumb = arch_str.eq_ignore_ascii_case("thumb");
        let (lang_id, compiler_id) = lang_for_arch_name(arch_str)?;
        let isa = load_or_cache_isa(
            &sleigh_dir,
            args.isa_cache_dir.as_deref(),
            lang_id,
            compiler_id,
        )?;

        if let Some(batch_path) = &args.batch {
            let file = fs::File::open(batch_path)
                .map_err(|e| format!("open batch `{}`: {e}", batch_path.display()))?;
            for (lineno, line) in io::BufReader::new(file).lines().enumerate() {
                let line = line.map_err(|e| format!("read line {}: {e}", lineno + 1))?;
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let case: BatchCase = serde_json::from_str(trimmed)
                    .map_err(|e| format!("parse batch line {}: {e}", lineno + 1))?;
                let code = decode_hex(&case.hex)?;
                let mut regs = Vec::new();
                for (k, v) in &case.regs {
                    regs.push((k.clone(), parse_u128(v)?));
                }
                let dump = if case.dump_regs.is_empty() {
                    args.dump_regs.clone()
                } else {
                    case.dump_regs.clone()
                };
                let mut out = match run_raw_case(
                    Arc::clone(&isa),
                    &code,
                    case.base,
                    case.entry.unwrap_or(case.base),
                    case.max_insns,
                    &regs,
                    &dump,
                    &case.mem,
                    case.thumb || is_thumb,
                    &case.stop_at,
                    &case.dump_mem,
                    None,
                ) {
                    Ok(o) => o,
                    Err(msg) => RunOutput {
                        id: Some(case.id.clone()),
                        exit: format!("case_error: {msg}"),
                        exit_code: None,
                        icount: 0,
                        pc: format!("{:#x}", case.entry.unwrap_or(case.base)),
                        regs: BTreeMap::new(),
                        flags: BTreeMap::new(),
                        mem_dumps: Vec::new(),
                        stdout_hex: String::new(),
                        stderr_hex: String::new(),
                        stdout: String::new(),
                    },
                };
                out.id = Some(case.id);
                let json = serde_json::to_string(&out).map_err(|e| e.to_string())?;
                println!("{json}");
            }
            return Ok(());
        }

        let code = if let Some(h) = &args.hex {
            decode_hex(h)?
        } else if let Some(p) = &args.bin {
            fs::read(p).map_err(|e| format!("read `{}`: {e}", p.display()))?
        } else {
            return Err("specify --hex, --bin, --elf, or --batch".to_string());
        };
        let stdin = match &args.stdin_hex {
            Some(h) => Some(decode_hex(h)?),
            None => None,
        };
        let out = run_raw_case(
            isa,
            &code,
            args.base,
            args.entry.unwrap_or(args.base),
            args.max_insns,
            &args.regs,
            &args.dump_regs,
            &[],
            is_thumb,
            &[],
            &[],
            stdin,
        )?;
        println!(
            "{}",
            serde_json::to_string(&out).map_err(|e| e.to_string())?
        );
        Ok(())
    }

    fn run_elf(elf_path: &Path, args: &Args, sleigh_dir: &Path) -> Result<(), String> {
        let bytes =
            fs::read(elf_path).map_err(|e| format!("read ELF `{}`: {e}", elf_path.display()))?;
        let elf_auxv = ElfAuxvInfo::parse(&bytes);
        let mut opts = LoadOptions::new()
            .with_load_dwarf(false)
            .with_load_dwarf_lines(false);
        // Rebase zero-based ET_DYN (static-PIE) to a canonical non-zero address so NULL derefs fault.
        if let Some(info) = elf_auxv
            && info.is_pie
            && info.min_load_vaddr == 0
        {
            opts = opts.with_base_addr(0x0040_0000);
        }
        let (db, report) = load_bytes(&bytes, &opts).map_err(|e| format!("load ELF: {e}"))?;
        let (lang_id, compiler_id) = lang_for_arch_id(report.arch)?;
        let isa = load_or_cache_isa(
            sleigh_dir,
            args.isa_cache_dir.as_deref(),
            lang_id,
            compiler_id,
        )?;
        let mut emu = Emulator::from_compiled_isa(isa);
        let view = db.view();
        emu.mmu_mut()
            .load_from_program_view(&view)
            .map_err(|e| format!("map ELF segments: {e}"))?;
        // Ensure zero-filled RW stack.
        let space = emu.isa_info().default_space;
        let stack_size = 2 * 1024 * 1024u64;
        let stack_base = DEFAULT_STACK_TOP - stack_size;
        emu.mmu_mut()
            .map_range(
                Address::new(space, stack_base),
                stack_size,
                PagePerm::RW | PagePerm::INIT,
            )
            .map_err(|e| format!("map stack: {e}"))?;

        let mut max_end = 0x1000_0000u64;
        for seg in view.segments() {
            if seg.perms.intersects(Perms::RWX) && seg.range.end > max_end {
                max_end = seg.range.end;
            }
        }
        let mut linux = LinuxUserEnv::new();
        linux.set_brk_base(max_end + 0x10000);
        for (guest_path, host_path) in &args.exec_images {
            let img = fs::read(host_path)
                .map_err(|e| format!("read --exec-image `{}`: {e}", host_path.display()))?;
            linux.register_exec_image(guest_path.clone(), img);
        }
        if let Some(h) = &args.stdin_hex {
            linux.set_stdin(decode_hex(h)?);
        }
        let argv_owned: Vec<String> = if args.argv.is_empty() {
            vec![elf_path.to_string_lossy().into_owned()]
        } else {
            args.argv.clone()
        };
        let argv_refs: Vec<&str> = argv_owned.iter().map(String::as_str).collect();
        let extra_auxv = match elf_auxv {
            Some(info) => {
                let load_bias = report.base_addr.wrapping_sub(info.min_load_vaddr);
                info.to_auxv_pairs(load_bias)
            }
            None => Vec::new(),
        };
        let entry = args
            .entry
            .or_else(|| report.entry_points.first().map(|a| a.offset))
            .or_else(|| {
                elf_auxv.map(|i| {
                    i.entry
                        .wrapping_add(report.base_addr.wrapping_sub(i.min_load_vaddr))
                })
            })
            .unwrap_or(report.base_addr);
        let isa_clone = emu.isa_info().clone();
        let mut cpu_tmp = emu.cpu().clone();
        let envp_refs: Vec<&str> = args.envp.iter().map(String::as_str).collect();
        linux
            .setup_initial_stack(
                &mut cpu_tmp,
                emu.mmu_mut(),
                &isa_clone,
                DEFAULT_STACK_TOP - 0x1000,
                &argv_refs,
                &envp_refs,
                &extra_auxv,
            )
            .map_err(|e| format!("setup stack: {e}"))?;
        *emu.cpu_mut() = cpu_tmp;
        let entry_addr = Address::new(space, entry);
        let (norm_entry, base_ctx, _) =
            gndli_lift::normalize_arm_interwork(emu.isa_info(), entry_addr, emu.context());
        let (mut entry_ctx, _, _) = gndli_lift::apply_context_paints(&view, norm_entry, base_ctx);
        if matches!(report.arch, ArchId::Thumb)
            || (matches!(report.arch, ArchId::Arm) && (entry & 1) != 0)
        {
            let (tm_mask, tm_val) = gndli_lift::tmode_mask_and_value(emu.isa_info(), true);
            entry_ctx = entry_ctx.apply_commit(tm_mask, tm_val);
        }
        emu.set_context(entry_ctx);
        emu.set_pc(norm_entry);
        for (name, val) in &args.regs {
            emu.set_reg(name, *val)
                .map_err(|e| format!("set reg {name}: {e}"))?;
        }
        let shared = Arc::new(Mutex::new(linux));
        emu.set_syscall_handler(Some(Box::new(SharedLinuxEnv(Arc::clone(&shared)))));
        let exit = emu.run(args.max_insns);
        let env_guard = shared
            .lock()
            .map_err(|_| "LinuxUserEnv mutex poisoned".to_string())?;
        let out = build_output(
            &emu,
            &exit,
            &args.dump_regs,
            &[],
            env_guard.stdout(),
            env_guard.stderr(),
        );
        println!(
            "{}",
            serde_json::to_string(&out).map_err(|e| e.to_string())?
        );
        Ok(())
    }

    // HYGIENE: raw test harness takes explicit per-vector CLI fields
    #[expect(clippy::too_many_arguments)]
    fn run_raw_case(
        isa: Arc<CompiledIsa>,
        code: &[u8],
        base: u64,
        entry: u64,
        max_insns: u64,
        regs: &[(String, u128)],
        dump_regs: &[String],
        mem_inits: &[MemInit],
        thumb: bool,
        stop_at: &[u64],
        dump_mem: &[MemDumpReq],
        stdin: Option<Vec<u8>>,
    ) -> Result<RunOutput, String> {
        let mut emu = Emulator::new(isa, EmulatorConfig::default());
        let space: AddressSpaceId = emu.isa_info().default_space;
        let code_map_len = ((code.len() as u64).max(1) + 0xfff) & !0xfff;
        let code_base_page = base & !0xfff;
        emu.mmu_mut()
            .map_range(
                Address::new(space, code_base_page),
                code_map_len + 0x1000,
                PagePerm::RWX | PagePerm::INIT,
            )
            .map_err(|e| format!("map code: {e}"))?;
        emu.mmu_mut()
            .write_bytes_raw(Address::new(space, base), code, true)
            .map_err(|e| format!("write code: {e}"))?;
        let stack_base = 0x7fff_0000 - 0x20000;
        emu.mmu_mut()
            .map_range(
                Address::new(space, stack_base),
                0x20000,
                PagePerm::RW | PagePerm::INIT,
            )
            .map_err(|e| format!("map stack: {e}"))?;
        for sp_name in ["RSP", "sp", "SP", "r13"] {
            if emu.isa_info().registers.by_name(sp_name).is_some() {
                emu.set_reg(sp_name, 0x7fff_0000 - 0x100)
                    .map_err(|e| e.to_string())?;
                break;
            }
        }
        let code_end_page = code_base_page.saturating_add(code_map_len + 0x1000);
        let mut mapped_pages: std::collections::BTreeSet<u64> = std::collections::BTreeSet::new();
        for p in (code_base_page..code_end_page).step_by(0x1000) {
            mapped_pages.insert(p);
        }
        for p in (stack_base..stack_base + 0x20000).step_by(0x1000) {
            mapped_pages.insert(p);
        }
        for init in mem_inits {
            let bytes = decode_hex(&init.hex)?;
            let first_page = init.addr & !0xfff;
            let len =
                ((((init.addr - first_page) + bytes.len() as u64) + 0xfff) & !0xfff).max(0x1000);
            for p in (first_page..first_page.saturating_add(len)).step_by(0x1000) {
                if mapped_pages.insert(p) {
                    emu.mmu_mut()
                        .map_range(
                            Address::new(space, p),
                            0x1000,
                            PagePerm::RW | PagePerm::INIT,
                        )
                        .map_err(|e| format!("map mem init: {e}"))?;
                }
            }
            emu.mmu_mut()
                .write_bytes_raw(Address::new(space, init.addr), &bytes, true)
                .map_err(|e| format!("write mem init: {e}"))?;
        }
        if thumb || (matches!(emu.isa_info().arch, ArchId::Arm | ArchId::Thumb) && (entry & 1) != 0)
        {
            let mut ctx = emu.context();
            if emu
                .isa_info()
                .set_context_field(&mut ctx, "TMode", 1)
                .is_ok()
            {
                emu.set_context(ctx);
            }
        }
        let clean_entry = if matches!(emu.isa_info().arch, ArchId::Arm | ArchId::Thumb) {
            entry & !1
        } else {
            entry
        };
        emu.set_pc(Address::new(space, clean_entry));
        for (name, val) in regs {
            emu.set_reg(name, *val)
                .map_err(|e| format!("set reg {name}: {e}"))?;
        }
        for &bp in stop_at {
            emu.add_breakpoint(Address::new(space, bp));
        }
        let mut linux = LinuxUserEnv::new();
        if let Some(s) = stdin {
            linux.set_stdin(s);
        }
        let shared = Arc::new(Mutex::new(linux));
        emu.set_syscall_handler(Some(Box::new(SharedLinuxEnv(Arc::clone(&shared)))));
        let exit = emu.run(max_insns);
        let env_guard = shared
            .lock()
            .map_err(|_| "LinuxUserEnv mutex poisoned".to_string())?;
        Ok(build_output(
            &emu,
            &exit,
            dump_regs,
            dump_mem,
            env_guard.stdout(),
            env_guard.stderr(),
        ))
    }

    fn build_output(
        emu: &Emulator,
        exit: &EmuExit,
        dump_regs: &[String],
        dump_mem: &[MemDumpReq],
        stdout: &[u8],
        stderr: &[u8],
    ) -> RunOutput {
        let mut regs = BTreeMap::new();
        let names: Vec<String> = if dump_regs.is_empty() {
            default_gp_regs(emu.isa_info().arch)
                .iter()
                .map(|s| (*s).to_string())
                .collect()
        } else {
            dump_regs.to_vec()
        };
        for name in names {
            if let Ok(v) = emu.get_reg(&name) {
                regs.insert(name, format!("{v:#x}"));
            }
        }
        let mut flags = BTreeMap::new();
        for fname in default_flag_regs(emu.isa_info().arch) {
            if let Ok(v) = emu.get_reg(fname) {
                flags.insert((*fname).to_string(), format!("{v:#x}"));
            }
        }
        let exit_code = match exit {
            EmuExit::SyscallExit(c) => Some(*c),
            _ => None,
        };
        let space = emu.isa_info().default_space;
        let mut mem_dumps = Vec::with_capacity(dump_mem.len());
        for req in dump_mem {
            let mut buf = vec![0u8; req.len];
            let hex = if emu
                .mmu()
                .read_bytes_ro(Address::new(space, req.addr), &mut buf)
                .is_ok()
            {
                encode_hex(&buf)
            } else {
                String::new()
            };
            mem_dumps.push(MemDumpOut {
                addr: format!("{:#x}", req.addr),
                hex,
            });
        }
        RunOutput {
            id: None,
            exit: exit.to_string(),
            exit_code,
            icount: emu.icount(),
            pc: format!("{:#x}", emu.pc().offset),
            regs,
            flags,
            mem_dumps,
            stdout_hex: encode_hex(stdout),
            stderr_hex: encode_hex(stderr),
            stdout: String::from_utf8_lossy(stdout).into_owned(),
        }
    }

    fn default_gp_regs(arch: ArchId) -> &'static [&'static str] {
        match arch {
            ArchId::X86_64 => &[
                "RAX", "RBX", "RCX", "RDX", "RSI", "RDI", "RBP", "RSP", "R8", "R9", "R10", "R11",
                "R12", "R13", "R14", "R15", "RIP",
            ],
            ArchId::Aarch64 => &[
                "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12",
                "x13", "x14", "x15", "x16", "x17", "x18", "x19", "x20", "x21", "x22", "x23", "x24",
                "x25", "x26", "x27", "x28", "x29", "x30", "sp", "pc",
            ],
            ArchId::Arm | ArchId::Thumb => &[
                "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10", "r11", "r12",
                "sp", "lr", "pc",
            ],
            ArchId::Riscv64 | ArchId::Riscv32 => &[
                "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1", "a0", "a1", "a2",
                "a3", "a4", "a5", "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9",
                "s10", "s11", "t3", "t4", "t5", "t6", "pc",
            ],
            _ => &[],
        }
    }

    fn default_flag_regs(arch: ArchId) -> &'static [&'static str] {
        match arch {
            ArchId::X86_64 => &[
                "CF", "PF", "AF", "ZF", "SF", "TF", "IF", "DF", "OF", "rflags",
            ],
            ArchId::Aarch64 => &["NG", "ZR", "CY", "OV", "nzcv"],
            ArchId::Arm | ArchId::Thumb => &["NG", "ZR", "CY", "OV", "TB", "cpsr"],
            _ => &[],
        }
    }

    fn lang_for_arch_name(name: &str) -> Result<(&'static str, Option<&'static str>), String> {
        match name.to_ascii_lowercase().as_str() {
            "x86_64" | "x64" | "amd64" => Ok(("x86:LE:64:default", Some("gcc"))),
            "aarch64" | "arm64" => Ok(("AARCH64:LE:64:v8A", Some("default"))),
            "arm" | "armv7" | "thumb" => Ok(("ARM:LE:32:v8", Some("default"))),
            "riscv64" | "rv64" | "rv64gc" => Ok(("RISCV:LE:64:default", Some("gcc"))),
            other => Err(format!("unsupported --arch `{other}`")),
        }
    }

    fn lang_for_arch_id(arch: ArchId) -> Result<(&'static str, Option<&'static str>), String> {
        match arch {
            ArchId::X86_64 => Ok(("x86:LE:64:default", Some("gcc"))),
            ArchId::Aarch64 => Ok(("AARCH64:LE:64:v8A", Some("default"))),
            ArchId::Arm | ArchId::Thumb => Ok(("ARM:LE:32:v8", Some("default"))),
            ArchId::Riscv64 => Ok(("RISCV:LE:64:default", Some("gcc"))),
            other => Err(format!("unsupported ELF arch `{other}`")),
        }
    }

    fn load_or_cache_isa(
        sleigh_dir: &Path,
        cache_dir: Option<&Path>,
        lang_id: &str,
        compiler_id: Option<&str>,
    ) -> Result<Arc<CompiledIsa>, String> {
        if let Some(dir) = cache_dir {
            return LanguageRegistry::load_or_refresh_cached(sleigh_dir, dir, lang_id, compiler_id)
                .map(Arc::new)
                .map_err(|e| format!("load/cache SLEIGH `{lang_id}`: {e}"));
        }
        let mut reg = LanguageRegistry::new();
        reg.scan_processors_dir(sleigh_dir)
            .map_err(|e| format!("scan SLEIGH dir: {e}"))?;
        let isa = reg
            .load_language(lang_id, compiler_id)
            .map_err(|e| format!("compile SLEIGH `{lang_id}`: {e}"))?;
        Ok(Arc::new(isa))
    }

    fn parse_args() -> Result<Args, String> {
        let mut args = Args {
            base: 0x10000,
            max_insns: 1_000_000,
            ..Args::default()
        };
        let mut it = env::args().skip(1);
        while let Some(arg) = it.next() {
            let mut next = || {
                it.next()
                    .ok_or_else(|| format!("missing value for `{arg}`"))
            };
            match arg.as_str() {
                "--arch" => args.arch = Some(next()?),
                "--sleigh-dir" => args.sleigh_dir = Some(PathBuf::from(next()?)),
                "--isa-cache-dir" => args.isa_cache_dir = Some(PathBuf::from(next()?)),
                "--hex" => args.hex = Some(next()?),
                "--bin" => args.bin = Some(PathBuf::from(next()?)),
                "--elf" => args.elf = Some(PathBuf::from(next()?)),
                "--batch" => args.batch = Some(PathBuf::from(next()?)),
                "--base" => args.base = parse_u128(&next()?)? as u64,
                "--entry" => args.entry = Some(parse_u128(&next()?)? as u64),
                "--max-insns" => args.max_insns = parse_u128(&next()?)? as u64,
                "--stdin-hex" => args.stdin_hex = Some(next()?),
                "--reg" => {
                    let pair = next()?;
                    let (k, v) = pair
                        .split_once('=')
                        .ok_or_else(|| format!("--reg expects NAME=VAL, got `{pair}`"))?;
                    args.regs.push((k.to_string(), parse_u128(v)?));
                }
                "--dump-regs" => {
                    for name in next()?.split(',') {
                        let t = name.trim();
                        if !t.is_empty() {
                            args.dump_regs.push(t.to_string());
                        }
                    }
                }
                "--arg" => args.argv.push(next()?),
                "--env" => args.envp.push(next()?),
                "--exec-image" => {
                    let pair = next()?;
                    let (gp, hp) = pair
                        .split_once('=')
                        .ok_or_else(|| format!("--exec-image expects GUEST=HOST, got `{pair}`"))?;
                    args.exec_images.push((gp.to_string(), PathBuf::from(hp)));
                }
                "--help" | "-h" => {
                    println!(
                        "Usage: emu_run --arch <x86_64|aarch64|arm|thumb|riscv64> [--sleigh-dir DIR] [--isa-cache-dir DIR] [--hex HEX | --bin FILE | --elf FILE | --batch JSONL] [--base ADDR] [--entry ADDR] [--reg K=V] [--dump-regs A,B] [--max-insns N]"
                    );
                    std::process::exit(0);
                }
                other => return Err(format!("unknown argument `{other}`")),
            }
        }
        Ok(args)
    }

    fn parse_u128(s: &str) -> Result<u128, String> {
        let t = s.trim();
        if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
            u128::from_str_radix(hex, 16).map_err(|e| format!("bad hex `{s}`: {e}"))
        } else {
            t.parse::<u128>()
                .map_err(|e| format!("bad integer `{s}`: {e}"))
        }
    }

    fn decode_hex(s: &str) -> Result<Vec<u8>, String> {
        let clean: String = s
            .chars()
            .filter(|c| !c.is_whitespace() && *c != '_')
            .collect();
        let clean = clean
            .strip_prefix("0x")
            .or_else(|| clean.strip_prefix("0X"))
            .unwrap_or(&clean);
        if !clean.len().is_multiple_of(2) {
            return Err(format!("odd-length hex string ({})", clean.len()));
        }
        let mut out = Vec::with_capacity(clean.len() / 2);
        for pair in clean.as_bytes().as_chunks::<2>().0 {
            let hi = hex_nibble(pair[0])?;
            let lo = hex_nibble(pair[1])?;
            out.push((hi << 4) | lo);
        }
        Ok(out)
    }

    fn hex_nibble(b: u8) -> Result<u8, String> {
        match b {
            b'0'..=b'9' => Ok(b - b'0'),
            b'a'..=b'f' => Ok(b - b'a' + 10),
            b'A'..=b'F' => Ok(b - b'A' + 10),
            _ => Err(format!("invalid hex character `{}`", b as char)),
        }
    }

    fn encode_hex(bytes: &[u8]) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
        out
    }
}

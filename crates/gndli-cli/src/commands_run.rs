// SPDX-License-Identifier: MIT OR Apache-2.0
//! `gndli run <elf> [-- <guest-args>...]` (`gndli-run` multi-call applet) backed by `gndli-emu`'s
//! `LinuxUserEnv` static/dynamic ELF loader, confined sysroot, and streaming stdio hooks.

#![forbid(unsafe_code)]

use std::io::{self, Write};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use gndli_agent::gndli_emu::{
    CodeInjector, CpuState, ElfExecRequest, EmuExit, Emulator, EmulatorConfig, HostFsMode,
    HostFsPolicy, LinuxUserConfig, LinuxUserConfigError, LinuxUserEnv, NondetSource, ReaderSource,
    SanitizerConfig, SoftMmu, SyscallHandler, SyscallKind, Tsan4B, UbsanChecker,
    UserSanitizerSuite, ViolationRing, WriterSink,
};
use gndli_agent::gndli_jit::{JitConfig, JitEngine};
use gndli_agent::gndli_sleigh::{DecodedInst, IsaInfo, PcodeInst, PcodeOp};
use gndli_agent::sandbox::parse_strict_bool;
use gndli_agent::{MAX_LOAD_BYTES, ProjectSession, SandboxMode};
use gndli_core::Address;
use gndli_loader::LoadOptions;
use serde::Serialize;

use crate::args::{
    CliCommand, parse_u64, reject_extra, resolve_sleigh_dir_for, split_flag, take_positional,
    take_val,
};
use crate::args_sub::GlobalPolicy;
use crate::commands::read_regular_file_bounded_checked;
use crate::error::CliError;
use crate::obs::SanitizeMode;

/// Default instruction budget for `gndli run` (large enough for dynamic glibc `ld.so` startup).
pub const DEFAULT_RUN_MAX_INSNS: u64 = 100_000_000;

/// Single-threaded guest TID assigned to [`UserSanitizerSuite`] during `gndli run --sanitize`.
const DEFAULT_RUN_TID: u32 = 1;

/// Maximum sanitizer finding lines retained and emitted per `gndli run` invocation.
const MAX_RUN_SANITIZER_REPORTS: usize = 1_024;

/// Usage string for `gndli run` / `gndli-run`.
pub(crate) const RUN_USAGE: &str = concat!(
    "Usage: gndli run <elf> [--sysroot DIR | --rw-sysroot DIR] [--host-fs[=BOOL]]\n",
    "         [--env KEY=VAL]... [--jit[=BOOL]] [--sanitize MODE[,MODE...]] [--max-insns N]\n",
    "         [--sleigh-dir DIR] [--cache DIR] [--secure] [--json] [-- <guest-args>...]\n",
    "  --sysroot DIR     Confined read-only host sysroot (requires --host-fs; denied under --secure)\n",
    "  --rw-sysroot DIR  Confined read-write host sysroot (requires --host-fs; denied under --secure)\n",
    "  --host-fs         Explicit opt-in for host sysroot access (fails closed under --secure)\n",
    "  --env KEY=VAL     Pass a guest environment variable (repeatable)\n",
    "  --jit             Execute via W^X Tier-1/2 JIT (denied under --secure)\n",
    "  --sanitize LIST   Comma-separated sanitizers: asan,msan,mte,scs,tsan,ubsan\n",
    "  --max-insns N     Maximum guest instructions (default 100000000)\n",
);

/// Parsed options for `gndli run`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunArgs {
    /// Path to the static or dynamic Linux ELF executable.
    pub binary: PathBuf,
    /// Guest `argv[1..]` arguments supplied after `--`.
    pub argv: Vec<String>,
    /// Guest `KEY=VAL` environment entries supplied via repeatable `--env`.
    pub env: Vec<String>,
    /// Optional confined read-only host sysroot directory (`--sysroot`).
    pub sysroot: Option<PathBuf>,
    /// Optional confined read-write host sysroot directory (`--rw-sysroot`).
    pub rw_sysroot: Option<PathBuf>,
    /// Explicit opt-in permitting host sysroot access (`--host-fs`; denied under `--secure`).
    pub host_fs: bool,
    /// Execute via Tier-1/2 JIT (`JitEngine`) when no code-injector sanitizer is active.
    pub jit: bool,
    /// Ordered unique list of dynamic sanitizers (`--sanitize`).
    pub sanitize_modes: Vec<SanitizeMode>,
    /// Maximum guest instruction budget.
    pub max_insns: u64,
    /// Optional SLEIGH processor directory override.
    pub sleigh_dir: Option<PathBuf>,
    /// Optional `.gisa` cache directory.
    pub cache: Option<PathBuf>,
    /// Emit structured JSON summary instead of raw guest stdout/stderr streams.
    pub json: bool,
    /// Active sandbox policy (`--secure`).
    pub sandbox: SandboxMode,
}

#[derive(Serialize)]
struct RunJsonOutput<'a> {
    exit: String,
    exit_code: Option<i32>,
    instructions: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    interp: Option<&'a str>,
    stdout: String,
    stderr: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    sanitizer_findings: Vec<String>,
}

struct SharedRunEnv(Arc<Mutex<LinuxUserEnv>>);

impl SyscallHandler for SharedRunEnv {
    fn handle_syscall(
        &mut self,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        addr: Address,
        kind: SyscallKind,
        nondet: Option<&mut dyn NondetSource>,
    ) -> Result<Option<i32>, EmuExit> {
        let mut guard = self
            .0
            .lock()
            .map_err(|err| EmuExit::HostTrap(format!("linux env lock poisoned: {err}")))?;
        guard.handle_syscall(cpu, mmu, isa, addr, kind, nondet)
    }
}

struct SharedSuiteInjector(Arc<Mutex<UserSanitizerSuite>>);

impl CodeInjector for SharedSuiteInjector {
    fn on_insn_start(&mut self, addr: Address, decoded: &DecodedInst, cpu: &CpuState) {
        if let Ok(mut g) = self.0.lock() {
            g.on_insn_start(addr, decoded, cpu);
        }
    }

    fn on_arith(&mut self, addr: Address, op: PcodeOp, lhs: u64, rhs: u64, width: u32) {
        if let Ok(mut g) = self.0.lock() {
            g.on_arith(addr, op, lhs, rhs, width);
        }
    }

    fn on_mem_read_atomic(&mut self, addr: Address, size: u32, is_atomic: bool) {
        if let Ok(mut g) = self.0.lock() {
            g.on_mem_read_atomic(addr, size, is_atomic);
        }
    }

    fn on_mem_write_atomic(&mut self, addr: Address, size: u32, is_atomic: bool) {
        if let Ok(mut g) = self.0.lock() {
            g.on_mem_write_atomic(addr, size, is_atomic);
        }
    }

    fn on_mem_fault(&mut self, pc: Address, addr: Address, size: u32, is_write: bool) {
        if let Ok(mut g) = self.0.lock() {
            g.on_mem_fault(pc, addr, size, is_write);
        }
    }

    fn take_pending_trap(&mut self) -> Option<EmuExit> {
        match self.0.lock() {
            Ok(mut g) => g.take_pending_trap(),
            Err(_poisoned) => None,
        }
    }

    fn on_pcode_op(&mut self, addr: Address, inst: &PcodeInst, effective_addr: Option<Address>) {
        if let Ok(mut g) = self.0.lock() {
            g.on_pcode_op(addr, inst, effective_addr);
        }
    }
}

/// Parse `gndli run <elf> [FLAGS...] [-- <guest-args>...]`.
pub(crate) fn parse_run(
    rest: &[String],
    mut json: bool,
    mut policy: GlobalPolicy,
) -> Result<CliCommand, CliError> {
    let mut sysroot: Option<PathBuf> = None;
    let mut rw_sysroot: Option<PathBuf> = None;
    let mut host_fs = false;
    let mut env = Vec::new();
    let mut jit = false;
    let mut sanitize_modes = Vec::new();
    let mut max_insns = DEFAULT_RUN_MAX_INSNS;
    let mut sleigh_dir = None;
    let mut cache = None;
    let mut pos = Vec::new();
    let mut after_dash = Vec::new();
    let mut literal = false;
    let mut iter = rest.iter();
    while let Some(arg) = iter.next() {
        if !literal && arg == "--" {
            literal = true;
            continue;
        }
        if literal {
            after_dash.push(arg.clone());
            continue;
        }
        if arg.starts_with('-') {
            let (flag, inline) = split_flag(arg);
            match flag {
                "--sysroot" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    if raw.is_empty() {
                        return Err(CliError::usage("--sysroot requires a non-empty path"));
                    }
                    sysroot = Some(PathBuf::from(raw));
                }
                "--rw-sysroot" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    if raw.is_empty() {
                        return Err(CliError::usage("--rw-sysroot requires a non-empty path"));
                    }
                    rw_sysroot = Some(PathBuf::from(raw));
                }
                "--host-fs" => {
                    host_fs = parse_strict_bool(flag, inline).map_err(CliError::usage)?;
                }
                "--env" => {
                    let raw = take_val(flag, inline, &mut iter)?;
                    let Some((key, _val)) = raw.split_once('=') else {
                        return Err(CliError::usage(format!(
                            "invalid --env `{raw}` (expected KEY=VAL)"
                        )));
                    };
                    if key.is_empty() || raw.contains('\0') {
                        return Err(CliError::usage(format!(
                            "invalid --env `{raw}` (key must be non-empty and free of NUL bytes)"
                        )));
                    }
                    env.push(raw);
                }
                "--jit" => jit = parse_strict_bool(flag, inline).map_err(CliError::usage)?,
                "--sanitize" => {
                    let modes = SanitizeMode::parse_list(&take_val(flag, inline, &mut iter)?)?;
                    for m in modes {
                        if m == SanitizeMode::Lsan {
                            return Err(CliError::usage(
                                "--sanitize lsan is not supported by `gndli run` (requires allocator hook routing; use `gndli emu --sanitize lsan`)",
                            ));
                        }
                        if !sanitize_modes.contains(&m) {
                            sanitize_modes.push(m);
                        }
                    }
                }
                "--max-insns" => max_insns = parse_u64(&take_val(flag, inline, &mut iter)?, flag)?,
                "--sleigh-dir" => {
                    sleigh_dir = Some(PathBuf::from(take_val(flag, inline, &mut iter)?));
                }
                "--cache" => cache = Some(PathBuf::from(take_val(flag, inline, &mut iter)?)),
                "--json" => json = true,
                _ if policy.try_parse_flag(flag, inline)? => {}
                _ => return Err(CliError::usage(format!("unknown option `{flag}` for run"))),
            }
        } else {
            pos.push(arg.clone());
        }
    }
    if sysroot.is_some() && rw_sysroot.is_some() {
        return Err(CliError::usage(
            "--sysroot and --rw-sysroot are mutually exclusive",
        ));
    }
    let (binary, argv) = if pos.is_empty() {
        let mut it = after_dash.into_iter();
        let bin = PathBuf::from(take_positional(&mut it, "elf")?);
        (bin, it.collect())
    } else {
        let mut it = pos.into_iter();
        let bin = PathBuf::from(take_positional(&mut it, "elf")?);
        reject_extra(&mut it)?;
        (bin, after_dash)
    };
    Ok(CliCommand::Run(RunArgs {
        binary,
        argv,
        env,
        sysroot,
        rw_sysroot,
        host_fs,
        jit,
        sanitize_modes,
        max_insns,
        sleigh_dir,
        cache,
        json,
        sandbox: policy.sandbox,
    }))
}

fn build_linux_config(args: &RunArgs) -> LinuxUserConfig {
    let host_fs = if let Some(ref rw) = args.rw_sysroot {
        HostFsMode::SysrootReadWrite(rw.clone())
    } else if let Some(ref ro) = args.sysroot {
        HostFsMode::SysrootReadOnly(ro.clone())
    } else {
        HostFsMode::HermeticOnly
    };
    let policy = if args.sandbox.is_secure() {
        HostFsPolicy::DeniedBySandbox
    } else {
        HostFsPolicy::Permitted
    };
    LinuxUserConfig {
        host_fs,
        allow_host_fs: args.host_fs,
        policy,
    }
}

struct ParsedRunSanitizers {
    config: SanitizerConfig,
    enable_mte: bool,
    suite: Option<UserSanitizerSuite>,
}

fn build_sanitizers(modes: &[SanitizeMode]) -> ParsedRunSanitizers {
    let mut cfg = SanitizerConfig::default();
    let mut enable_mte = false;
    let mut enable_tsan = false;
    let mut enable_ubsan = false;
    for mode in modes {
        match mode {
            SanitizeMode::Asan => cfg.asan_heap = true,
            SanitizeMode::Msan => cfg.msan_uninit = true,
            SanitizeMode::Mte => enable_mte = true,
            SanitizeMode::Scs => cfg.shadow_call_stack = true,
            SanitizeMode::Tsan => enable_tsan = true,
            SanitizeMode::Ubsan => enable_ubsan = true,
            SanitizeMode::Lsan => {}
        }
    }
    let suite = (enable_tsan || enable_ubsan).then(|| UserSanitizerSuite {
        tsan: enable_tsan.then(Tsan4B::new),
        ubsan: enable_ubsan.then(UbsanChecker::new),
        cxx_eh: None,
        active_tid: DEFAULT_RUN_TID,
    });
    ParsedRunSanitizers {
        config: cfg,
        enable_mte,
        suite,
    }
}

/// Execute a static or dynamic Linux ELF under `LinuxUserEnv`.
pub(crate) fn cmd_run<W: Write, E: Write>(
    args: &RunArgs,
    stream_live_stdio: bool,
    out: &mut W,
    err: &mut E,
) -> Result<(), CliError> {
    if args.jit {
        args.sandbox.check_jit()?;
    }
    let cfg = build_linux_config(args);
    let mut env = LinuxUserEnv::with_config(&cfg).map_err(|e| match e {
        LinuxUserConfigError::DeniedBySandbox => {
            CliError::runtime(format!("sandbox violation: {e}"))
        }
        other => CliError::runtime(other.to_string()),
    })?;
    let image = read_regular_file_bounded_checked(&args.binary, MAX_LOAD_BYTES, args.sandbox)?;
    let session = ProjectSession::with_paths(
        resolve_sleigh_dir_for(args.sleigh_dir.as_deref(), args.sandbox),
        args.cache.clone(),
    );
    session.set_sandbox_mode(args.sandbox)?;
    let (_report, _loaded, _note) =
        session.load_binary_bytes(&image, &LoadOptions::default(), true)?;
    let isa = session.ensure_isa()?;

    let live = stream_live_stdio && !args.json;
    if live {
        env.set_stdout_sink(Some(Arc::new(Mutex::new(WriterSink::new(io::stdout())))));
        env.set_stderr_sink(Some(Arc::new(Mutex::new(WriterSink::new(io::stderr())))));
        env.set_stdin_source(Some(Arc::new(Mutex::new(ReaderSource::new(io::stdin())))));
    }

    let parsed_san = build_sanitizers(&args.sanitize_modes);
    let mut emu = Emulator::from_compiled_isa(isa);
    if !args.sanitize_modes.is_empty() {
        emu.set_config(EmulatorConfig {
            sanitizers: parsed_san.config,
            ..EmulatorConfig::default()
        });
        let extras = emu.extras_mut();
        if extras.violation_ring.is_none() {
            extras.violation_ring = Some(Arc::new(ViolationRing::default()));
        }
    }
    if parsed_san.enable_mte {
        emu.mmu_mut().set_mte_enabled(true);
    }
    let suite_shared = parsed_san.suite.map(|s| Arc::new(Mutex::new(s)));
    let has_injector = suite_shared.is_some();
    if let Some(ref shared_suite) = suite_shared {
        emu.set_code_injector(Some(Box::new(SharedSuiteInjector(Arc::clone(
            shared_suite,
        )))));
    }

    let argv0 = args.binary.to_string_lossy().into_owned();
    let mut argv_refs = Vec::with_capacity(args.argv.len() + 1);
    argv_refs.push(argv0.as_str());
    for a in &args.argv {
        argv_refs.push(a.as_str());
    }
    let envp_refs: Vec<&str> = args.env.iter().map(String::as_str).collect();
    let isa_info = emu.isa_info().clone();
    let mut cpu = emu.cpu().clone();
    let load_report = env
        .load_elf_executable(
            &mut cpu,
            emu.mmu_mut(),
            &isa_info,
            &ElfExecRequest {
                image: &image,
                argv: &argv_refs,
                envp: &envp_refs,
            },
        )
        .map_err(|e| {
            CliError::runtime(format!(
                "failed to load ELF `{}`: {e}",
                args.binary.display()
            ))
        })?;
    let entry_pc = cpu.pc;
    *emu.cpu_mut() = cpu;
    emu.set_pc(entry_pc);

    let shared = Arc::new(Mutex::new(env));
    emu.set_syscall_handler(Some(Box::new(SharedRunEnv(Arc::clone(&shared)))));

    let exit = if args.jit && !has_injector {
        let mut jit = JitEngine::new(JitConfig::default())
            .map_err(|e| CliError::runtime(format!("JIT init failed: {e}")))?;
        jit.run(&mut emu, args.max_insns)
            .map_err(|e| CliError::runtime(format!("JIT run failed: {e}")))?
    } else {
        emu.run(args.max_insns)
    };
    let instructions = emu.icount();
    let sanitizer_findings = collect_run_sanitizer_findings(&emu, suite_shared.as_ref());
    let env_guard = shared
        .lock()
        .map_err(|e| CliError::runtime(format!("linux env lock poisoned: {e}")))?;
    let exit_code = match exit {
        EmuExit::SyscallExit(code) => Some(code),
        _ => None,
    };
    if args.json {
        let payload = RunJsonOutput {
            exit: exit.to_string(),
            exit_code,
            instructions,
            interp: load_report.interp_path.as_deref(),
            stdout: String::from_utf8_lossy(env_guard.stdout()).into_owned(),
            stderr: String::from_utf8_lossy(env_guard.stderr()).into_owned(),
            sanitizer_findings,
        };
        serde_json::to_writer_pretty(&mut *out, &payload)?;
        writeln!(out)?;
        out.flush()?;
    } else {
        if !live {
            if !env_guard.stdout().is_empty() {
                out.write_all(env_guard.stdout())?;
                out.flush()?;
            }
            if !env_guard.stderr().is_empty() {
                err.write_all(env_guard.stderr())?;
                err.flush()?;
            }
        }
        if !sanitizer_findings.is_empty() {
            for finding in &sanitizer_findings {
                writeln!(err, "sanitizer: {finding}")?;
            }
            err.flush()?;
        }
    }
    match exit_code {
        Some(0) => Ok(()),
        Some(code) => Err(CliError::ExitCode(code)),
        None => Err(CliError::runtime(format!(
            "guest exited abnormally: {exit}"
        ))),
    }
}

fn push_sanitizer_finding(out: &mut Vec<String>, msg: String) {
    if out.len() < MAX_RUN_SANITIZER_REPORTS {
        out.push(msg);
    }
}

fn collect_run_sanitizer_findings(
    emu: &Emulator,
    suite_shared: Option<&Arc<Mutex<UserSanitizerSuite>>>,
) -> Vec<String> {
    let mut findings = Vec::new();
    if let Some(ring) = emu.extras().and_then(|e| e.violation_ring.clone()) {
        while let Some(rec) = ring.try_pop() {
            push_sanitizer_finding(
                &mut findings,
                format!("{:?} at pc={:#x} addr={:#x}", rec.code, rec.pc, rec.addr),
            );
        }
        let dropped = ring.dropped();
        if dropped > 0 {
            let msg = format!("ViolationRing overflow: {dropped} record(s) dropped");
            if findings.len() < MAX_RUN_SANITIZER_REPORTS {
                findings.push(msg);
            } else if let Some(last) = findings.last_mut() {
                *last = msg;
            }
        }
    }
    if let Some(suite_arc) = suite_shared
        && let Ok(suite) = suite_arc.lock()
    {
        for f in suite.all_findings() {
            push_sanitizer_finding(
                &mut findings,
                format!(
                    "{:?} tid={} pc={:#x} addr={:#x}: {}",
                    f.kind, f.tid, f.pc, f.addr, f.detail
                ),
            );
        }
    }
    findings
}

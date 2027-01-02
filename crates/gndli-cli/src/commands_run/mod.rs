// SPDX-License-Identifier: MIT OR Apache-2.0
//! `gndli run <binary> [-- <guest-args>...]` (`gndli-run` multi-call applet) backed by
//! `gndli-emu`'s `LinuxUserEnv` (ELF), `Win32UserEnv` (PE32/PE32+), and `DarwinUserEnv`
//! (Mach-O 64-bit `arm64`/`x86_64`), with canonical Safe Mode (`--secure` / `--secure-os`),
//! in-memory CoW VFS (`--rootfs`), bounded resource limits, sanitizers, taint, and Lua hooks.

#![forbid(unsafe_code)]

mod lua;
mod parse;
mod safe;
#[cfg(test)]
mod tests;

pub use parse::{DEFAULT_RUN_MAX_INSNS, RunArgs, RunNetMode, RunTargetOs};
pub(crate) use parse::{RUN_USAGE, parse_run};
pub(crate) use safe::{resolve_run_limits, validate_run_safe_policy};

use std::io::{self, Write};
use std::path::Path;
use std::sync::{Arc, Mutex};

#[cfg(feature = "lua")]
use gndli_agent::LuaRunReport;
use gndli_agent::gndli_emu::{
    CowVfs, CpuState, DarwinExecRequest, DarwinUserEnv, ElfExecRequest, EmuExit, Emulator,
    EmulatorConfig, HostFsMode, HostFsPolicy, LinuxNetMode, LinuxUserConfig, LinuxUserConfigError,
    LinuxUserEnv, MockNetEvent, NondetSource, ReaderSource, SanitizerConfig, SharedSyscallHook,
    SoftMmu, SyscallHandler, SyscallKind, SyscallTraceEntry, TraceCollector, Tsan4B, UbsanChecker,
    UntrustedLimits, UserSanitizerSuite, ViolationRing, Win32ExecRequest, Win32UserEnv, WriterSink,
    is_macho_image, is_pe_image, load_rootfs_tar_path, run_emulator_with_limits,
};
use gndli_agent::gndli_jit::{JitConfig, JitEngine, JitStats};
use gndli_agent::gndli_sleigh::IsaInfo;
use gndli_agent::{MAX_LOAD_BYTES, ProjectSession, format_hex_addr};
use gndli_core::{Address, ShadowTagMode};
use gndli_loader::{BinaryFormat, LoadOptions};
use serde::Serialize;

use crate::args::resolve_sleigh_dir_for;
use crate::commands::read_regular_file_bounded_checked;
#[cfg(feature = "lua")]
use crate::commands_v2::write_lua_text_report;
use crate::commands_v2::{DrcovWriteSpec, write_session_drcov_ranges};
use crate::dto::HexRangePairDto;
use crate::error::CliError;
use crate::obs::{EmuObservabilityFlags, ObsSupport, SanitizeMode};

use self::lua::CompositeRunInjector;
#[cfg(feature = "lua")]
use self::lua::{PreparedRunLua, run_hooks_bounded};
use self::safe::ResolvedRunLimits;

/// Single-threaded guest TID assigned to [`UserSanitizerSuite`] during `gndli run --sanitize`.
const DEFAULT_RUN_TID: u32 = 1;

/// Maximum sanitizer finding lines retained and emitted per `gndli run` invocation.
const MAX_RUN_SANITIZER_REPORTS: usize = 1_024;

/// Maximum recorded syscall trace entries per `gndli run --strace` / `--dump-syscalls` invocation.
const MAX_RUN_STRACE_ENTRIES: usize = 10_000;

#[derive(Default, Serialize)]
struct RunJitStatsDto {
    tier0_insns: u64,
    tier1_entries: u64,
    tier1_insns: u64,
    tier2_entries: u64,
    tier2_insns: u64,
    tier1_compiles: u64,
    tier2_compiles: u64,
    cache_hits: u64,
    cache_misses: u64,
    chain_links: u64,
    smc_invalidations: u64,
    flushes: u64,
    active_slots: usize,
    promotions: u64,
    bailouts: u64,
    l1_hits: u64,
    l1_misses: u64,
}

impl RunJitStatsDto {
    const fn from_jit_stats(st: &JitStats) -> Self {
        Self {
            tier0_insns: st.tier0_insns,
            tier1_entries: st.tier1_entries,
            tier1_insns: st.tier1_insns,
            tier2_entries: st.tier2_entries,
            tier2_insns: st.tier2_insns,
            tier1_compiles: st.tier1_compiles,
            tier2_compiles: st.tier2_compiles,
            cache_hits: st.cache_hits,
            cache_misses: st.cache_misses,
            chain_links: st.chain_links,
            smc_invalidations: st.smc_invalidations,
            flushes: st.flushes,
            active_slots: st.active_slots,
            promotions: st.promotions,
            bailouts: st.bailouts,
            l1_hits: st.l1_hits,
            l1_misses: st.l1_misses,
        }
    }

    fn tier0_only(tier0_insns: u64) -> Self {
        Self {
            tier0_insns,
            ..Self::default()
        }
    }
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
    #[serde(skip_serializing_if = "Vec::is_empty")]
    strace: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    syscalls: Vec<SyscallTraceEntry>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    mock_net_events: Vec<MockNetEvent>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    taint_sinks: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    drcov_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    drcov_blocks: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    executed_blocks: Option<Vec<HexRangePairDto>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    jit_stats: Option<RunJitStatsDto>,
    #[cfg(feature = "lua")]
    #[serde(skip_serializing_if = "Option::is_none")]
    lua: Option<&'a LuaRunReport>,
}

enum ActiveRunEnv {
    Linux(Box<LinuxUserEnv>),
    Win32(Box<Win32UserEnv>),
    Darwin(Box<DarwinUserEnv>),
}

impl ActiveRunEnv {
    fn stdout(&self) -> &[u8] {
        match self {
            Self::Linux(e) => e.stdout(),
            Self::Win32(e) => e.stdout(),
            Self::Darwin(e) => e.stdout(),
        }
    }

    fn stderr(&self) -> &[u8] {
        match self {
            Self::Linux(e) => e.stderr(),
            Self::Win32(e) => e.stderr(),
            Self::Darwin(e) => e.stderr(),
        }
    }

    fn syscall_trace(&self) -> Vec<SyscallTraceEntry> {
        match self {
            Self::Linux(e) => e.syscall_trace().to_vec(),
            Self::Win32(_) | Self::Darwin(_) => Vec::new(),
        }
    }

    fn mock_net_events(&self) -> Vec<MockNetEvent> {
        match self {
            Self::Linux(e) => e.mock_net_events().to_vec(),
            Self::Win32(_) | Self::Darwin(_) => Vec::new(),
        }
    }

    fn attach_live_stdio(&mut self) {
        let out = Some(Arc::new(Mutex::new(WriterSink::new(io::stdout())))
            as Arc<Mutex<dyn gndli_agent::gndli_emu::GuestOutputSink>>);
        let err = Some(Arc::new(Mutex::new(WriterSink::new(io::stderr())))
            as Arc<Mutex<dyn gndli_agent::gndli_emu::GuestOutputSink>>);
        let inp = Some(Arc::new(Mutex::new(ReaderSource::new(io::stdin())))
            as Arc<Mutex<dyn gndli_agent::gndli_emu::GuestInputSource>>);
        match self {
            Self::Linux(e) => {
                e.set_stdout_sink(out);
                e.set_stderr_sink(err);
                e.set_stdin_source(inp);
            }
            Self::Win32(e) => {
                e.set_stdout_sink(out);
                e.set_stderr_sink(err);
                e.set_stdin_source(inp);
            }
            Self::Darwin(e) => {
                e.set_stdout_sink(out);
                e.set_stderr_sink(err);
                e.set_stdin_source(inp);
            }
        }
    }

    fn handle_syscall(
        &mut self,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        addr: Address,
        kind: SyscallKind,
        nondet: Option<&mut dyn NondetSource>,
    ) -> Result<Option<i32>, EmuExit> {
        match self {
            Self::Linux(e) => e.handle_syscall(cpu, mmu, isa, addr, kind, nondet),
            Self::Win32(e) => e.handle_syscall(cpu, mmu, isa, addr, kind, nondet),
            Self::Darwin(e) => e.handle_syscall(cpu, mmu, isa, addr, kind, nondet),
        }
    }
}

struct SharedRunEnv {
    env: Arc<Mutex<ActiveRunEnv>>,
    strace: Option<Arc<Mutex<Vec<String>>>>,
}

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
            .env
            .lock()
            .map_err(|err| EmuExit::HostTrap(format!("user env lock poisoned: {err}")))?;
        let res = guard.handle_syscall(cpu, mmu, isa, addr, kind, nondet);
        if let Some(ref log) = self.strace
            && let Ok(mut entries) = log.lock()
            && entries.len() < MAX_RUN_STRACE_ENTRIES
        {
            let outcome = match &res {
                Ok(Some(code)) => format!("exit({code})"),
                Ok(None) => "ok".to_string(),
                Err(exit) => format!("stop({exit})"),
            };
            entries.push(format!("{:#x} {kind:?} -> {outcome}", addr.offset));
        }
        res
    }
}

fn build_user_config(args: &RunArgs) -> LinuxUserConfig {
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

const fn to_linux_net_mode(mode: RunNetMode) -> LinuxNetMode {
    match mode {
        RunNetMode::None => LinuxNetMode::Disabled,
        RunNetMode::Mock => LinuxNetMode::Mock,
        RunNetMode::Host => LinuxNetMode::Host,
    }
}

const fn to_untrusted_limits(resolved: &ResolvedRunLimits) -> UntrustedLimits {
    UntrustedLimits {
        max_steps: Some(resolved.max_steps),
        timeout_ms: resolved.timeout_ms,
        max_ram_bytes: resolved.max_ram_bytes,
        max_vfs_bytes: resolved.max_vfs_bytes,
        max_fds: resolved.max_fds,
        max_procs: resolved.max_procs,
        max_output_bytes: resolved.max_output_bytes,
        deterministic: resolved.deterministic,
        scrub_env: resolved.clear_env,
    }
}

fn map_config_err(err: LinuxUserConfigError) -> CliError {
    match err {
        LinuxUserConfigError::DeniedBySandbox => {
            CliError::runtime(format!("sandbox violation: {err}"))
        }
        other => CliError::runtime(other.to_string()),
    }
}

fn detect_target_os(args: &RunArgs, format: BinaryFormat, image: &[u8]) -> RunTargetOs {
    if args.target_os != RunTargetOs::Auto {
        return args.target_os;
    }
    match format {
        BinaryFormat::Pe => RunTargetOs::Windows,
        BinaryFormat::MachO => RunTargetOs::MacOs,
        BinaryFormat::Elf => RunTargetOs::Linux,
        BinaryFormat::Raw | BinaryFormat::Unknown => {
            if is_pe_image(image) {
                RunTargetOs::Windows
            } else if is_macho_image(image) {
                RunTargetOs::MacOs
            } else {
                RunTargetOs::Linux
            }
        }
    }
}

struct ParsedRunSanitizers {
    config: SanitizerConfig,
    enable_mte: bool,
    suite: Option<UserSanitizerSuite>,
}

fn build_sanitizers(modes: &[SanitizeMode], obs: &EmuObservabilityFlags) -> ParsedRunSanitizers {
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
        ubsan: enable_ubsan.then(|| {
            let mut checker = UbsanChecker::new();
            checker.set_check_alignment(obs.ubsan_align);
            checker.set_trap_on_error(obs.ubsan_trap);
            checker
        }),
        cxx_eh: None,
        active_tid: DEFAULT_RUN_TID,
    });
    ParsedRunSanitizers {
        config: cfg,
        enable_mte,
        suite,
    }
}

struct LoadedUserGuest {
    env: ActiveRunEnv,
    load_bias: u64,
    main_entry: u64,
    interp_path: Option<String>,
}

struct RootfsMount {
    vfs: CowVfs,
    oci_workdir: Option<String>,
}

struct LinuxGuestSetup {
    net_mode: LinuxNetMode,
    limits: UntrustedLimits,
    rootfs: Option<RootfsMount>,
    syscall_hook: Option<SharedSyscallHook>,
    trace_syscalls: bool,
}

struct GuestImageInput<'a> {
    image: &'a [u8],
    argv_refs: &'a [&'a str],
    envp_refs: &'a [&'a str],
    binary: &'a Path,
}

fn load_guest_for_os(
    resolved_os: RunTargetOs,
    cfg: &LinuxUserConfig,
    linux_setup: LinuxGuestSetup,
    emu: &mut Emulator,
    input: &GuestImageInput<'_>,
) -> Result<LoadedUserGuest, CliError> {
    let isa_info = emu.isa_info().clone();
    let mut cpu = emu.cpu().clone();
    let loaded = match resolved_os {
        RunTargetOs::Auto | RunTargetOs::Linux => {
            let mut env = LinuxUserEnv::with_config(cfg).map_err(map_config_err)?;
            env.set_limits(linux_setup.limits);
            env.set_net_mode(linux_setup.net_mode)
                .map_err(map_config_err)?;
            if let Some(mount) = linux_setup.rootfs {
                env.mount_cow_vfs(mount.vfs);
                if let Some(ref wd) = mount.oci_workdir {
                    env.set_cwd(wd);
                }
            }
            if linux_setup.trace_syscalls {
                env.set_syscall_trace_limit(MAX_RUN_STRACE_ENTRIES);
            }
            if let Some(hook) = linux_setup.syscall_hook {
                env.set_syscall_hook(Some(hook));
            }
            let req = ElfExecRequest {
                image: input.image,
                argv: input.argv_refs,
                envp: input.envp_refs,
            };
            let rep = env
                .load_elf_executable(&mut cpu, emu.mmu_mut(), &isa_info, &req)
                .map_err(|e| {
                    CliError::runtime(format!(
                        "failed to load ELF `{}`: {e}",
                        input.binary.display()
                    ))
                })?;
            env.start_deadline();
            LoadedUserGuest {
                env: ActiveRunEnv::Linux(Box::new(env)),
                load_bias: rep.load_bias,
                main_entry: rep.main_entry,
                interp_path: rep.interp_path,
            }
        }
        RunTargetOs::Windows => {
            let mut env = Win32UserEnv::with_config(cfg).map_err(map_config_err)?;
            let req = Win32ExecRequest {
                image: input.image,
                argv: input.argv_refs,
                envp: input.envp_refs,
                base_override: None,
            };
            let rep = env
                .load_pe_executable(&mut cpu, emu.mmu_mut(), &isa_info, &req)
                .map_err(|e| {
                    CliError::runtime(format!(
                        "failed to load PE `{}`: {e}",
                        input.binary.display()
                    ))
                })?;
            LoadedUserGuest {
                env: ActiveRunEnv::Win32(Box::new(env)),
                load_bias: 0,
                main_entry: rep.entry_point,
                interp_path: None,
            }
        }
        RunTargetOs::MacOs => {
            let mut env = DarwinUserEnv::with_config(cfg).map_err(map_config_err)?;
            let req = DarwinExecRequest {
                image: input.image,
                argv: input.argv_refs,
                envp: input.envp_refs,
            };
            let rep = env
                .load_macho_executable(&mut cpu, emu.mmu_mut(), &isa_info, &req)
                .map_err(|e| {
                    CliError::runtime(format!(
                        "failed to load Mach-O `{}`: {e}",
                        input.binary.display()
                    ))
                })?;
            LoadedUserGuest {
                env: ActiveRunEnv::Darwin(Box::new(env)),
                load_bias: 0,
                main_entry: rep.entry_point,
                interp_path: rep.dylinker_path,
            }
        }
    };
    let entry_pc = cpu.pc;
    *emu.cpu_mut() = cpu;
    emu.set_pc(entry_pc);
    Ok(loaded)
}

fn load_rootfs_and_image(
    args: &RunArgs,
    max_vfs_bytes: usize,
) -> Result<(Option<RootfsMount>, Vec<u8>), CliError> {
    let Some(ref rootfs_path) = args.rootfs else {
        let image = read_regular_file_bounded_checked(&args.binary, MAX_LOAD_BYTES, args.sandbox)?;
        return Ok((None, image));
    };
    args.sandbox.check_regular_input(rootfs_path)?;
    let (vfs, report) = load_rootfs_tar_path(rootfs_path, max_vfs_bytes).map_err(|err| {
        CliError::runtime(format!(
            "--rootfs `{}` rejected: {err}",
            rootfs_path.display()
        ))
    })?;
    let bin_str = args.binary.to_string_lossy();
    let image = if let Some(in_vfs) = vfs.read_file(&bin_str) {
        if in_vfs.len() > MAX_LOAD_BYTES {
            return Err(CliError::runtime(format!(
                "in-rootfs binary `{bin_str}` exceeds maximum size ({MAX_LOAD_BYTES} bytes)"
            )));
        }
        in_vfs
    } else if args.sandbox.is_secure()
        && (bin_str.starts_with("/bin/")
            || bin_str.starts_with("/sbin/")
            || bin_str.starts_with("/usr/")
            || bin_str.starts_with("/lib/")
            || bin_str.starts_with("/lib64/"))
    {
        return Err(CliError::runtime(format!(
            "binary `{bin_str}` not found inside --rootfs archive `{}` (refusing host system binary fallback in --secure mode)",
            rootfs_path.display()
        )));
    } else {
        read_regular_file_bounded_checked(&args.binary, MAX_LOAD_BYTES, args.sandbox)?
    };
    Ok((
        Some(RootfsMount {
            vfs,
            oci_workdir: report.oci_workdir,
        }),
        image,
    ))
}

fn parse_shebang_interpreter(image: &[u8]) -> Option<&str> {
    let rest = image.strip_prefix(b"#!")?;
    let line = rest
        .split(|&b| b == b'\n' || b == b'\r')
        .next()
        .unwrap_or(&[]);
    let text = match std::str::from_utf8(line) {
        Ok(s) => s,
        Err(_utf8) => return None,
    };
    text.split_ascii_whitespace().next()
}

fn resolve_shebang_probe_image(
    image: &[u8],
    rootfs: Option<&RootfsMount>,
    args: &RunArgs,
) -> Result<Option<Vec<u8>>, CliError> {
    let mut cur = image;
    let mut owned: Option<Vec<u8>> = None;
    for _ in 0..4 {
        let Some(interp) = parse_shebang_interpreter(cur) else {
            return Ok(owned);
        };
        let bytes = if let Some(mount) = rootfs {
            mount.vfs.read_file(interp).ok_or_else(|| {
                CliError::runtime(format!(
                    "shebang interpreter `{interp}` not found in --rootfs"
                ))
            })?
        } else if args.sandbox.is_secure() {
            return Err(CliError::runtime(format!(
                "shebang interpreter `{interp}` requires --rootfs in --secure mode"
            )));
        } else if let Some(sr) = args.rw_sysroot.as_deref().or(args.sysroot.as_deref()) {
            let rel = interp.trim_start_matches('/');
            let full = sr.join(rel);
            std::fs::read(&full).map_err(|err| {
                CliError::runtime(format!(
                    "failed to read shebang interpreter `{}`: {err}",
                    full.display()
                ))
            })?
        } else {
            std::fs::read(interp).map_err(|err| {
                CliError::runtime(format!(
                    "failed to read shebang interpreter `{interp}`: {err}"
                ))
            })?
        };
        owned = Some(bytes);
        cur = owned.as_deref().unwrap_or(&[]);
    }
    Err(CliError::runtime(
        "shebang interpreter recursion depth exceeded",
    ))
}

fn setup_taint_sources(emu: &mut Emulator, obs: &EmuObservabilityFlags) -> Result<(), CliError> {
    if !obs.taint && obs.taint_regs.is_empty() && obs.taint_sink_regs.is_empty() {
        return Ok(());
    }
    emu.set_shadow_mode(ShadowTagMode::BitExact);
    let isa = emu.isa_info().clone();
    for reg in &obs.taint_regs {
        let vn = isa.registers.varnode_by_name(reg).ok_or_else(|| {
            CliError::usage(format!(
                "unknown --taint-reg `{reg}` for arch `{}`",
                isa.arch
            ))
        })?;
        emu.shadow_mut()
            .set_reg_range(vn.offset as usize, vn.size as usize, 1);
    }
    Ok(())
}

fn collect_taint_sinks(
    emu: &mut Emulator,
    obs: &EmuObservabilityFlags,
) -> Result<Vec<String>, CliError> {
    let mut hits = Vec::new();
    let isa = emu.isa_info().clone();
    for reg in &obs.taint_sink_regs {
        let vn = isa.registers.varnode_by_name(reg).ok_or_else(|| {
            CliError::usage(format!(
                "unknown --taint-sink-reg `{reg}` for arch `{}`",
                isa.arch
            ))
        })?;
        let tag = emu
            .shadow_mut()
            .get_reg_range(vn.offset as usize, vn.size as usize);
        if tag != 0 {
            hits.push(format!("{reg}:{tag:#x}"));
        }
    }
    Ok(hits)
}

/// Execute an ELF (Linux), PE (Windows), or Mach-O (macOS) binary in user-mode emulation.
pub(crate) fn cmd_run<W: Write, E: Write>(
    args: &RunArgs,
    stream_live_stdio: bool,
    out: &mut W,
    err: &mut E,
) -> Result<(), CliError> {
    validate_run_safe_policy(args)?;
    ObsSupport::RUN.validate(
        &args.obs,
        "gndli run",
        false,
        "use `gndli emu` for allocator hooks and full user-mode observability",
    )?;
    if args.sanitize_modes.contains(&SanitizeMode::Lsan) {
        return Err(CliError::usage(
            "--sanitize lsan is not supported by `gndli run` (requires allocator hook routing; use `gndli emu --sanitize lsan`)",
        ));
    }
    let resolved_limits = resolve_run_limits(args);
    let untrusted_limits = to_untrusted_limits(&resolved_limits);
    let cfg = build_user_config(args);
    cfg.validate().map_err(map_config_err)?;

    #[cfg(feature = "lua")]
    let mut prepared_lua = PreparedRunLua::load(&args.obs, args.sandbox)?;
    #[cfg(not(feature = "lua"))]
    self::lua::check_no_lua_requested(&args.obs, args.sandbox)?;

    let (rootfs_mount, image) = load_rootfs_and_image(args, resolved_limits.max_vfs_bytes)?;
    let shebang_probe = resolve_shebang_probe_image(&image, rootfs_mount.as_ref(), args)?;
    let probe_bytes = shebang_probe.as_deref().unwrap_or(&image);
    let session = ProjectSession::with_paths(
        resolve_sleigh_dir_for(args.sleigh_dir.as_deref(), args.sandbox),
        args.cache.clone(),
    );
    session.set_sandbox_mode(args.sandbox)?;
    let (load_meta, _loaded, _note) =
        session.load_binary_bytes(probe_bytes, &LoadOptions::default(), true)?;
    let isa = session.ensure_isa()?;
    let resolved_os = detect_target_os(args, load_meta.format, probe_bytes);

    let sanitize_modes = if args.obs.sanitize_modes.is_empty() {
        &args.sanitize_modes
    } else {
        &args.obs.sanitize_modes
    };
    let parsed_san = build_sanitizers(sanitize_modes, &args.obs);
    let mut emu = Emulator::from_compiled_isa(isa);
    if !sanitize_modes.is_empty() {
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
    setup_taint_sources(&mut emu, &args.obs)?;

    let suite_shared = parsed_san.suite.map(|s| Arc::new(Mutex::new(s)));
    #[cfg(feature = "lua")]
    let lua_injector = prepared_lua
        .as_mut()
        .and_then(|lua| lua.code_injector.take());
    #[cfg(feature = "lua")]
    let composite = CompositeRunInjector::new(suite_shared.clone(), lua_injector);
    #[cfg(not(feature = "lua"))]
    let composite = CompositeRunInjector::new(suite_shared.clone());
    let has_injector = composite.is_some();
    if let Some(inj) = composite {
        emu.set_code_injector(Some(Box::new(inj)));
    }
    #[cfg(feature = "lua")]
    if let Some(ref lua) = prepared_lua {
        lua.attach_userops(&mut emu)?;
    }

    let argv0 = args.binary.to_string_lossy().into_owned();
    let mut argv_refs = Vec::with_capacity(args.argv.len() + 1);
    argv_refs.push(argv0.as_str());
    for a in &args.argv {
        argv_refs.push(a.as_str());
    }
    let effective_env = untrusted_limits.build_guest_env(&args.env);
    let envp_refs: Vec<&str> = effective_env.iter().map(String::as_str).collect();
    #[cfg(feature = "lua")]
    let lua_syscall_hook = prepared_lua
        .as_mut()
        .and_then(|lua| lua.syscall_hook.take());
    #[cfg(not(feature = "lua"))]
    let lua_syscall_hook: Option<SharedSyscallHook> = None;

    let mut loaded = load_guest_for_os(
        resolved_os,
        &cfg,
        LinuxGuestSetup {
            net_mode: to_linux_net_mode(args.net_mode),
            limits: untrusted_limits,
            rootfs: rootfs_mount,
            syscall_hook: lua_syscall_hook,
            trace_syscalls: args.dump_syscalls || args.obs.strace.is_some(),
        },
        &mut emu,
        &GuestImageInput {
            image: &image,
            argv_refs: &argv_refs,
            envp_refs: &envp_refs,
            binary: &args.binary,
        },
    )?;

    let live = stream_live_stdio && !args.json;
    if live {
        loaded.env.attach_live_stdio();
    }

    let wants_trace = args.obs.trace_blocks || args.obs.dump_blocks || args.obs.drcov.is_some();
    let strace_log = args
        .obs
        .strace
        .as_ref()
        .map(|_| Arc::new(Mutex::new(Vec::new())));
    let shared = Arc::new(Mutex::new(loaded.env));
    emu.set_syscall_handler(Some(Box::new(SharedRunEnv {
        env: Arc::clone(&shared),
        strace: strace_log.as_ref().map(Arc::clone),
    })));

    let mut collector = wants_trace.then(TraceCollector::new);
    let mut jit_stats = None;
    #[cfg(feature = "lua")]
    let mut lua_stopped_by = None;
    #[cfg(feature = "lua")]
    let mut hook_reg = prepared_lua
        .as_mut()
        .and_then(|lua| lua.hook_registry.take());
    #[cfg(feature = "lua")]
    let has_lua_hooks = hook_reg.is_some();
    #[cfg(not(feature = "lua"))]
    let has_lua_hooks = false;

    let can_jit = args.jit
        && !args.sandbox.is_secure()
        && !has_injector
        && !has_lua_hooks
        && collector.is_none()
        && strace_log.is_none()
        && !args.dump_syscalls
        && untrusted_limits.timeout_ms.is_none()
        && !args.obs.taint;

    let exit = if can_jit {
        let mut jit = JitEngine::new(JitConfig::default())
            .map_err(|e| CliError::runtime(format!("JIT init failed: {e}")))?;
        let res = jit
            .run(&mut emu, resolved_limits.max_steps)
            .map_err(|e| CliError::runtime(format!("JIT run failed: {e}")))?;
        if args.obs.jit_stats {
            jit_stats = Some(RunJitStatsDto::from_jit_stats(jit.stats()));
        }
        res
    } else {
        #[cfg(feature = "lua")]
        if let Some(ref mut reg) = hook_reg {
            let (ex, stop) = run_hooks_bounded(reg, &mut emu, &untrusted_limits)?;
            lua_stopped_by = stop;
            ex
        } else {
            run_emulator_with_limits(&mut emu, &untrusted_limits, collector.as_mut())
        }
        #[cfg(not(feature = "lua"))]
        {
            run_emulator_with_limits(&mut emu, &untrusted_limits, collector.as_mut())
        }
    };

    let instructions = emu.icount();
    if args.obs.jit_stats && jit_stats.is_none() {
        jit_stats = Some(RunJitStatsDto::tier0_only(instructions));
    }
    let executed_ranges: Vec<(u64, u64)> = collector
        .as_ref()
        .map(|c| {
            c.executed_block_ranges()
                .into_iter()
                .map(|r| (r.start, r.end))
                .collect()
        })
        .unwrap_or_default();
    let drcov_blocks = if let Some(ref dest) = args.obs.drcov {
        Some(write_session_drcov_ranges(
            &DrcovWriteSpec {
                session: &session,
                binary: &args.binary,
                report: &load_meta,
                load_bias: loaded.load_bias,
                entry_override: Some(loaded.main_entry),
            },
            &executed_ranges,
            dest,
        )?)
    } else {
        None
    };
    let strace = match strace_log {
        Some(ref log) => log
            .lock()
            .map_err(|e| CliError::runtime(format!("strace lock poisoned: {e}")))?
            .clone(),
        None => Vec::new(),
    };
    let sanitizer_findings = collect_run_sanitizer_findings(&emu, suite_shared.as_ref());
    let taint_sinks = collect_taint_sinks(&mut emu, &args.obs)?;
    #[cfg(feature = "lua")]
    let lua_report = match prepared_lua.as_ref() {
        Some(lua) => Some(lua.finish_report(args.obs.lua_label(), lua_stopped_by)?),
        None => None,
    };

    let env_guard = shared
        .lock()
        .map_err(|e| CliError::runtime(format!("user env lock poisoned: {e}")))?;
    let syscalls = if args.dump_syscalls {
        env_guard.syscall_trace()
    } else {
        Vec::new()
    };
    let mock_net_events = env_guard.mock_net_events();
    let exit_code = match exit {
        EmuExit::SyscallExit(code) => Some(code),
        _ => None,
    };
    let report_blocks = args.obs.trace_blocks || args.obs.dump_blocks;
    if args.json {
        let payload = RunJsonOutput {
            exit: exit.to_string(),
            exit_code,
            instructions,
            interp: loaded.interp_path.as_deref(),
            stdout: String::from_utf8_lossy(env_guard.stdout()).into_owned(),
            stderr: String::from_utf8_lossy(env_guard.stderr()).into_owned(),
            sanitizer_findings,
            strace,
            syscalls,
            mock_net_events,
            taint_sinks,
            drcov_path: args.obs.drcov.as_ref().map(|p| p.display().to_string()),
            drcov_blocks,
            executed_blocks: report_blocks.then(|| {
                executed_ranges
                    .iter()
                    .map(|&(s, e)| HexRangePairDto(format_hex_addr(s), format_hex_addr(e)))
                    .collect()
            }),
            jit_stats,
            #[cfg(feature = "lua")]
            lua: lua_report.as_ref(),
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
        let mut wrote_diag = false;
        if let (Some(dest), Some(n)) = (&args.obs.drcov, drcov_blocks) {
            writeln!(err, "drcov:   {} ({n} bbs)", dest.display())?;
            wrote_diag = true;
        }
        if report_blocks {
            for &(s, e) in &executed_ranges {
                writeln!(err, "bb: [{}, {})", format_hex_addr(s), format_hex_addr(e))?;
                wrote_diag = true;
            }
        }
        for line in &strace {
            writeln!(err, "strace: {line}")?;
            wrote_diag = true;
        }
        for sc in &syscalls {
            writeln!(
                err,
                "syscall: #{} {}({}) = {}{}",
                sc.seq,
                sc.name,
                sc.num,
                sc.ret,
                if sc.overridden { " [hooked]" } else { "" }
            )?;
            wrote_diag = true;
        }
        if let Some(ref stats) = jit_stats {
            let rendered = serde_json::to_string(stats)?;
            writeln!(err, "jit_stats: {rendered}")?;
            wrote_diag = true;
        }
        for finding in &sanitizer_findings {
            writeln!(err, "sanitizer: {finding}")?;
            wrote_diag = true;
        }
        #[cfg(feature = "lua")]
        if let Some(ref rep) = lua_report {
            write_lua_text_report(rep, err)?;
            wrote_diag = true;
        }
        if wrote_diag {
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

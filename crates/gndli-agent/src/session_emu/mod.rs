//! Emulation, CoW snapshot, time-travel debugging, symbiosis, and full-system `sys_boot` helpers.

mod dto;

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use gndli_core::{Address, ArchId, Endianness, RevisionId, ShadowTagMode};
use gndli_emu::{
    AllocOverrideTable, AllocPolicy, AllocWireConfig, CpuState, DEFAULT_STACK_TOP, EmuExit,
    Emulator, EmulatorConfig, LinuxUserEnv, NondetSource, PAGE_MASK, PAGE_SIZE, PagePerm, SoftMmu,
    SyscallHandler, SyscallKind, TtdCursor, TtdSession, UserSanitizerSuite,
};
use gndli_jit::{JitConfig, JitEngine};
use gndli_sleigh::{CompiledIsa, IsaInfo};
// HYGIENE: compat wrapper removed in w13-mcp-typed
use serde_json::Value;

pub use dto::{
    EmuFidelityDto, EmuFidelityHitDto, EmuRunRequest, EmuRunSummary, EmuSnapshotDto, GpuFrame,
    JitStatsDto, SysBootRequest, SysBootSummary, SysFidelityDto, SysGpuSpec, TtdSeekDto,
};

use crate::codec::{encode_hex, format_hex_addr};
use crate::error::AgentError;
use crate::session::{SessionInner, load_isa_into_cache};
use crate::session_emu_attack::{
    AttackReportDto, EmuAttackMode, EmuAttackProbe, SysAttackMode, finish_emu_attack,
    install_sys_attack_probe, run_sys_attack_if_enabled,
};
use crate::session_emu_obs::{
    EmuObsCollectInput, ParsedSanitizer, build_user_sanitizer_suite, collect_emu_obs,
    ensure_violation_ring, init_linux_user_stack, install_alloc_router_for_run,
    install_emu_injectors, parse_sanitize_mode, perms_to_page_perm, seed_taint_sources,
    serialize_emu_fidelity_dto, validate_guest_argv_envp, validate_taint_spec,
};
use crate::session_sys::{collect_board_uart, load_board_images};

/// Default Linux user-mode stack size mapped for `emu_run` (`64 KiB`).
const DEFAULT_EMU_STACK_SIZE: u64 = 64 * 1024;

/// Maximum per-instruction stepping budget for detailed TTD hit tracking.
const DETAILED_TTD_STEP_LIMIT: u64 = 4_096;

/// Maximum recorded strace entries per `emu_run` invocation.
const MAX_STRACE_ENTRIES: usize = 4_096;

/// Shared `SyscallHandler` adapter wrapping `Arc<Mutex<LinuxUserEnv>>` so `SessionInner` can
/// inspect captured `stdout`, `stderr`, and `exit_code` (and optional strace lines) after `emu_run`.
struct SharedLinuxEnv {
    env: Arc<Mutex<LinuxUserEnv>>,
    strace: Option<Arc<Mutex<Vec<String>>>>,
}

impl SyscallHandler for SharedLinuxEnv {
    fn handle_syscall(
        &mut self,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        addr: Address,
        kind: SyscallKind,
        nondet: Option<&mut dyn NondetSource>,
    ) -> Result<Option<i32>, EmuExit> {
        let mut env = self
            .env
            .lock()
            .map_err(|err| EmuExit::HostTrap(format!("linux env lock poisoned: {err}")))?;
        let res = env.handle_syscall(cpu, mmu, isa, addr, kind, nondet);
        if let Some(ref log) = self.strace
            && let Ok(mut entries) = log.lock()
            && entries.len() < MAX_STRACE_ENTRIES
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

/// Parse `--alloc-mode` / MCP `emu.alloc_mode` into an [`AllocPolicy`] (excluding `Preload`).
fn parse_alloc_policy(raw: &str) -> Result<AllocPolicy, AgentError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "native" => Ok(AllocPolicy::Native),
        "redzone" => Ok(AllocPolicy::Redzone),
        "guard" | "guard-page" => Ok(AllocPolicy::GuardPage),
        "guard-underflow" | "guard-page-underflow" => Ok(AllocPolicy::GuardPageUnderflow),
        other => Err(AgentError::InvalidArgument(format!(
            "invalid alloc_mode `{other}` (expected native|redzone|guard|guard-underflow)"
        ))),
    }
}

/// Resolve the [`CompiledIsa`] used by `emu_run` and `emu_serve_gdb`.
pub(crate) fn resolve_emu_isa(
    inner: &mut SessionInner,
    arch_override: Option<ArchId>,
) -> Result<Arc<CompiledIsa>, AgentError> {
    if let Some(arch) = arch_override {
        let endian = arch.default_endianness().unwrap_or(Endianness::Little);
        load_isa_into_cache(inner, arch, endian)
    } else if let Some(ref existing) = inner.isa {
        Ok(Arc::clone(existing))
    } else if let Some(ref db) = inner.db {
        load_isa_into_cache(inner, db.arch(), db.endian())
    } else {
        Err(AgentError::NoIsaLoaded(
            "load a binary/ISA or specify `arch` for emu_run".to_string(),
        ))
    }
}

/// Map `req.raw_bytes` (or the active project's segments), a scratch stack, optional
/// [`LinuxUserEnv`], entry PC, and initial registers onto `emu`.
pub(crate) fn populate_emu_from_request(
    inner: &SessionInner,
    emu: &mut Emulator,
    isa: &Arc<CompiledIsa>,
    req: &EmuRunRequest,
) -> Result<Option<Arc<Mutex<LinuxUserEnv>>>, AgentError> {
    let space = isa.info().default_space;
    let use_linux = req.linux_user.unwrap_or(req.raw_bytes.is_none());
    let has_arg_env = !req.argv.is_empty() || !req.envp.is_empty();
    if has_arg_env {
        validate_guest_argv_envp(&req.argv, &req.envp)?;
        if !use_linux {
            return Err(AgentError::InvalidArgument(
                "guest `argv`/`envp` require `linux_user` mode".to_string(),
            ));
        }
    }
    let mut linux_env: Option<Arc<Mutex<LinuxUserEnv>>> = None;

    let stack_perms = if emu.config().sanitizers.msan_uninit {
        PagePerm::RW
    } else {
        PagePerm::RW | PagePerm::INIT
    };

    if let Some(ref code) = req.raw_bytes {
        let base = req.base.unwrap_or(0x1000);
        let page_base = base & !PAGE_MASK;
        let end = base
            .saturating_add(code.len() as u64)
            .max(base.saturating_add(1));
        let page_len = end
            .saturating_sub(page_base)
            .div_ceil(PAGE_SIZE as u64)
            .saturating_mul(PAGE_SIZE as u64);
        emu.mmu_mut()
            .map_range(
                Address::new(space, page_base),
                page_len,
                PagePerm::RWX | PagePerm::INIT,
            )
            .map_err(|f| AgentError::Emu(gndli_emu::EmuError::Memory(f)))?;
        emu.mmu_mut()
            .write_bytes_raw(Address::new(space, base), code, true)
            .map_err(|f| AgentError::Emu(gndli_emu::EmuError::Memory(f)))?;
        // Map a small scratch stack well away from `base` if it doesn't overlap.
        let stack_base = DEFAULT_STACK_TOP.saturating_sub(DEFAULT_EMU_STACK_SIZE);
        if stack_base >= page_base.saturating_add(page_len) {
            let _mapped = emu.mmu_mut().map_range(
                Address::new(space, stack_base),
                DEFAULT_EMU_STACK_SIZE,
                stack_perms,
            );
        }
        emu.set_pc(Address::new(space, req.entry.unwrap_or(base)));
    } else {
        let view = inner.db.as_ref().ok_or(AgentError::NoProjectLoaded)?.view();
        for seg in view.segments() {
            let start = seg.range.start;
            let end = seg.range.end;
            let p_start = start & !PAGE_MASK;
            let p_end = end
                .div_ceil(PAGE_SIZE as u64)
                .saturating_mul(PAGE_SIZE as u64);
            let p_len = p_end.saturating_sub(p_start).max(PAGE_SIZE as u64);
            let perms = perms_to_page_perm(seg.perms) | PagePerm::INIT;
            emu.mmu_mut()
                .map_range(Address::new(seg.range.space, p_start), p_len, perms)
                .map_err(|f| AgentError::Emu(gndli_emu::EmuError::Memory(f)))?;
            if !seg.bytes.is_empty() {
                emu.mmu_mut()
                    .write_bytes_raw(Address::new(seg.range.space, start), &seg.bytes, true)
                    .map_err(|f| AgentError::Emu(gndli_emu::EmuError::Memory(f)))?;
            }
        }
        let entry = req
            .entry
            .or_else(|| {
                inner
                    .load_report
                    .as_ref()
                    .and_then(|r| r.entry_points.first().map(|a| a.offset))
            })
            .or_else(|| view.functions().next().map(|f| f.entry.offset))
            .unwrap_or(0);
        let stack_base = DEFAULT_STACK_TOP.saturating_sub(DEFAULT_EMU_STACK_SIZE);
        emu.mmu_mut()
            .map_range(
                Address::new(space, stack_base),
                DEFAULT_EMU_STACK_SIZE,
                stack_perms,
            )
            .map_err(|f| AgentError::Emu(gndli_emu::EmuError::Memory(f)))?;
        if use_linux {
            let mut env = LinuxUserEnv::new();
            if !req.stdin.is_empty() {
                env.set_stdin(req.stdin.clone());
            }
            init_linux_user_stack(
                &mut env,
                emu,
                inner.load_report.as_ref(),
                &req.argv,
                &req.envp,
            )?;
            let shared = Arc::new(Mutex::new(env));
            let strace = req.strace.as_ref().map(|_| Arc::clone(&inner.strace_log));
            emu.set_syscall_handler(Some(Box::new(SharedLinuxEnv {
                env: Arc::clone(&shared),
                strace,
            })));
            linux_env = Some(shared);
        }
        emu.set_pc(Address::new(space, entry));
    }

    if use_linux && linux_env.is_none() {
        let mut env = LinuxUserEnv::new();
        if !req.stdin.is_empty() {
            env.set_stdin(req.stdin.clone());
        }
        if has_arg_env {
            init_linux_user_stack(&mut env, emu, None, &req.argv, &req.envp)?;
        }
        let shared = Arc::new(Mutex::new(env));
        let strace = req.strace.as_ref().map(|_| Arc::clone(&inner.strace_log));
        emu.set_syscall_handler(Some(Box::new(SharedLinuxEnv {
            env: Arc::clone(&shared),
            strace,
        })));
        linux_env = Some(shared);
    }

    for (name, &val) in &req.regs {
        emu.set_reg(name, val)?;
    }
    Ok(linux_env)
}

#[cfg(feature = "lua")]
pub(crate) fn new_shared_linux_env(
    env: Arc<Mutex<LinuxUserEnv>>,
    strace: Option<Arc<Mutex<Vec<String>>>>,
) -> Box<dyn SyscallHandler> {
    Box::new(SharedLinuxEnv { env, strace })
}

/// Prepared emulator state returned by [`prepare_emu_run`].
pub(crate) struct PreparedEmuRun {
    pub(crate) isa: Arc<CompiledIsa>,
    pub(crate) max_insns: u64,
    pub(crate) needs_tier0_obs: bool,
    pub(crate) taint_enabled: bool,
    pub(crate) enable_lsan: bool,
    pub(crate) alloc_hooks_installed: Option<usize>,
    pub(crate) user_sanitizer: Option<Arc<Mutex<UserSanitizerSuite>>>,
    pub(crate) attack_mode: Option<EmuAttackMode>,
    pub(crate) attack_probe: Option<EmuAttackProbe>,
    pub(crate) attack_pre_snap: Option<gndli_emu::EmuSnapshot>,
    pub(crate) attack_pre_linux_env: Option<LinuxUserEnv>,
}

/// Inputs passed to [`finalize_emu_run`].
pub(crate) struct FinalizeEmuInput<'a> {
    pub(crate) req: &'a EmuRunRequest,
    pub(crate) isa: &'a CompiledIsa,
    pub(crate) exit_label: String,
    pub(crate) sanitizer_trap: Option<String>,
    pub(crate) route_jit: bool,
    pub(crate) taint_enabled: bool,
    pub(crate) enable_lsan: bool,
    pub(crate) alloc_hooks_installed: Option<usize>,
    pub(crate) user_sanitizer: Option<&'a Arc<Mutex<UserSanitizerSuite>>>,
    pub(crate) attack_report: Option<AttackReportDto>,
    pub(crate) decode_problem_id: Option<u64>,
}

/// Prepare `inner.emu` (and optional sanitizer/allocator/taint state) for `req`.
pub(crate) fn prepare_emu_run(
    inner: &mut SessionInner,
    req: &EmuRunRequest,
    force_fresh: bool,
) -> Result<PreparedEmuRun, AgentError> {
    if req.use_jit {
        inner.sandbox_mode.check_jit()?;
    }
    let max_insns = req.max_insns.clamp(1, 10_000_000);
    let isa = resolve_emu_isa(inner, req.arch)?;
    let space = isa.info().default_space;
    let parsed_san = match req.sanitize.as_deref() {
        Some(mode) => parse_sanitize_mode(mode)?,
        None => ParsedSanitizer::default(),
    };
    let explicit_policy = match req.alloc_mode.as_deref() {
        Some(am) => Some(parse_alloc_policy(am)?),
        None => None,
    };
    let mut overrides = AllocOverrideTable::new();
    for spec in &req.alloc_fns {
        let _inserted = overrides
            .parse_and_insert(spec)
            .map_err(AgentError::InvalidArgument)?;
    }
    let needs_default_redzone = parsed_san.config.asan_heap
        || parsed_san.enable_mte
        || parsed_san.config.msan_uninit
        || !overrides.is_empty();
    let effective_policy = if parsed_san.enable_lsan {
        match explicit_policy {
            Some(AllocPolicy::Native) => {
                return Err(AgentError::InvalidArgument(
                    "sanitize `lsan` requires a drop-in alloc_mode (redzone|guard|guard-underflow), not `native`"
                        .to_string(),
                ));
            }
            Some(p) => Some(p),
            None => Some(AllocPolicy::Redzone),
        }
    } else if needs_default_redzone {
        explicit_policy.or(Some(AllocPolicy::Redzone))
    } else {
        explicit_policy
    };
    let taint_enabled = req.taint
        || !req.taint_regs.is_empty()
        || !req.taint_mem.is_empty()
        || !req.taint_sink_regs.is_empty()
        || !req.taint_sink_mem.is_empty();
    if taint_enabled {
        validate_taint_spec(isa.info(), &req.taint_regs, &req.taint_mem, "taint source")?;
        validate_taint_spec(
            isa.info(),
            &req.taint_sink_regs,
            &req.taint_sink_mem,
            "taint sink",
        )?;
    }
    let attack_mode =
        EmuAttackMode::parse_optional(req.attack.as_deref(), !req.taint_regs.is_empty())?;
    let has_alloc_policy = effective_policy.is_some();
    // Keep `asan`, `msan`, `mte`, `lsan`, and `alloc_mode` JIT-eligible via `JitEngine`'s
    // breakpoint and fault-replay paths; only require Tier-0 for `CodeInjector`/SCS/taint/strace.
    let needs_tier0_obs = parsed_san.needs_user_suite()
        || parsed_san.config.shadow_call_stack
        || taint_enabled
        || req.strace.is_some()
        || attack_mode.is_some();
    let has_obs_config = req.sanitize.is_some()
        || has_alloc_policy
        || taint_enabled
        || req.strace.is_some()
        || attack_mode.is_some();
    let fresh = force_fresh
        || req.reset
        || req.raw_bytes.is_some()
        || !req.argv.is_empty()
        || !req.envp.is_empty()
        || inner.emu.is_none()
        || has_obs_config;
    let user_sanitizer = build_user_sanitizer_suite(&parsed_san, req.ubsan_align, req.ubsan_trap);
    let attack_probe = attack_mode.and_then(EmuAttackProbe::for_mode);
    let mut attack_pre_snap = None;
    let mut attack_pre_linux_env = None;
    let alloc_cfg = effective_policy.map(|policy| AllocWireConfig {
        policy,
        space,
        secure: inner.sandbox_mode.is_secure(),
        deep_alloc_detect: req.deep_alloc_detect,
        overrides,
        ..AllocWireConfig::default()
    });
    let view = inner.db.as_ref().map(gndli_core::ProgramDb::view);
    let lift_cache = Arc::clone(&inner.lift_cache);
    let mut alloc_hooks_installed = None;

    if fresh {
        let mut emu = Emulator::from_compiled_isa(Arc::clone(&isa));
        // Mark executed instruction bytes so SMC overwrites are recorded in both
        // `run_with_trace` and `record_ttd` modes for subsequent `symbiosis_commit`.
        emu.set_config(EmulatorConfig {
            mark_executed_code: true,
            sanitizers: parsed_san.config,
            ..*emu.config()
        });
        if parsed_san.enable_mte {
            emu.mmu_mut().set_mte_enabled(true);
        }
        if taint_enabled || req.sanitize.is_some() || has_alloc_policy {
            ensure_violation_ring(&mut emu);
        }
        if taint_enabled {
            emu.shadow_mut().set_mode(ShadowTagMode::BitExact);
        }
        install_emu_injectors(&mut emu, user_sanitizer.as_ref(), attack_probe.as_ref());
        if let Ok(mut log) = inner.strace_log.lock() {
            log.clear();
        }
        inner.jit = None;
        inner.trace.clear();
        inner.ttd = None;
        inner.ttd_hits.clear();
        inner.emu_stdout.clear();
        inner.emu_stderr.clear();
        inner.emu_exit_code = None;
        inner.linux_env = populate_emu_from_request(inner, &mut emu, &isa, req)?;
        if let Some(ref suite) = user_sanitizer
            && let Some(ref shared_env) = inner.linux_env
            && let Ok(mut env) = shared_env.lock()
        {
            env.set_user_sanitizers(Some(Arc::clone(suite)));
        }
        if taint_enabled {
            seed_taint_sources(&mut emu, isa.info(), &req.taint_regs, &req.taint_mem);
        }
        if let Some(cfg) = alloc_cfg {
            alloc_hooks_installed = Some(install_alloc_router_for_run(
                &mut emu,
                view.as_ref(),
                &isa,
                &lift_cache,
                cfg,
            )?);
        }
        if matches!(
            attack_mode,
            Some(EmuAttackMode::Glitch | EmuAttackMode::ConstantTime | EmuAttackMode::Revizor)
        ) {
            attack_pre_snap = Some(emu.snapshot());
            attack_pre_linux_env = inner.linux_env.as_ref().and_then(|arc| match arc.lock() {
                Ok(env) => Some(env.clone()),
                Err(_p) => None,
            });
        }
        inner.emu = Some(emu);
    } else if let Some(ref mut emu) = inner.emu {
        // Note: `has_obs_config` forces `fresh = true` whenever sanitize, alloc_mode,
        // taint_enabled, strace, or attack is active, so this reuse branch only updates PC/regs.
        if let Some(entry) = req.entry {
            emu.set_pc(Address::new(space, entry));
        }
        for (name, &val) in &req.regs {
            emu.set_reg(name, val)?;
        }
    }

    Ok(PreparedEmuRun {
        isa,
        max_insns,
        needs_tier0_obs,
        taint_enabled,
        enable_lsan: parsed_san.enable_lsan,
        alloc_hooks_installed,
        user_sanitizer,
        attack_mode,
        attack_probe,
        attack_pre_snap,
        attack_pre_linux_env,
    })
}

/// Run `inner.emu` for up to `max_insns` instructions under TTD recording.
pub(crate) fn run_emu_ttd(inner: &mut SessionInner, max_insns: u64) -> Result<EmuExit, AgentError> {
    let emu = inner.emu.as_mut().ok_or(AgentError::NoEmulator)?;
    if inner.ttd.is_none() {
        let snap = emu.snapshot();
        inner.ttd = Some(TtdSession::new(snap, 1024));
    }
    let ttd = inner.ttd.as_mut().ok_or(AgentError::NoTtdSession)?;
    if max_insns <= DETAILED_TTD_STEP_LIMIT {
        let mut last_exit = EmuExit::StepLimit;
        for _ in 0..max_insns {
            let pc = emu.pc();
            let count = inner.ttd_hits.entry(pc).or_insert(0);
            *count = count.saturating_add(1);
            inner.trace.record_insn(pc, 1);
            let step_exit = ttd.record_run(emu, 1);
            last_exit = step_exit.clone();
            if !matches!(step_exit, EmuExit::StepLimit) {
                break;
            }
        }
        Ok(last_exit)
    } else {
        Ok(ttd.record_run(emu, max_insns))
    }
}

/// Collect SMC events, sampled registers, stdout/stderr, and summary stats after emulation.
pub(crate) fn finalize_emu_run(
    inner: &mut SessionInner,
    input: FinalizeEmuInput<'_>,
) -> Result<EmuRunSummary, AgentError> {
    let emu = inner.emu.as_mut().ok_or(AgentError::NoEmulator)?;
    let smc = emu.drain_smc_events();
    let smc_count = smc.len();
    if !smc.is_empty() {
        inner.trace.capture_smc_from_mmu(emu.mmu(), &smc);
    }

    let pc = emu.pc();
    let icount = emu.icount();
    let fidelity = serde_json::to_value(serialize_emu_fidelity_dto(emu.fidelity()))?;

    let mut reg_map = BTreeMap::new();
    for name in input.req.regs.keys() {
        if let Ok(v) = emu.get_reg(name) {
            let _prev = reg_map.insert(name.clone(), format!("0x{v:x}"));
        }
    }
    for name in canonical_summary_regs(input.isa.info().arch) {
        if !reg_map.contains_key(*name)
            && let Ok(v) = emu.get_reg(name)
        {
            let _prev = reg_map.insert((*name).to_string(), format!("0x{v:x}"));
        }
    }
    if reg_map.is_empty() {
        for rdef in input.isa.registers().all().iter().take(16) {
            if let Ok(v) = emu.get_reg(&rdef.name) {
                let _prev = reg_map.insert(rdef.name.clone(), format!("0x{v:x}"));
            }
        }
    }

    if let Some(ref shared) = inner.linux_env
        && let Ok(env) = shared.lock()
    {
        inner.emu_stdout = env.stdout().to_vec();
        inner.emu_stderr = env.stderr().to_vec();
        inner.emu_exit_code = env.exit_code();
    }

    let jit_stats = if input.req.jit_stats {
        match inner.jit.as_ref() {
            Some(j) => {
                let st = j.stats();
                let dto = JitStatsDto {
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
                    host_simd_tier: st.host_simd_tier,
                };
                Some(serde_json::to_value(dto)?)
            }
            None => None,
        }
    } else {
        None
    };
    let strace = if input.req.strace.is_some() {
        inner
            .strace_log
            .lock()
            .map(|l| l.clone())
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let obs = collect_emu_obs(
        emu,
        &EmuObsCollectInput {
            isa: input.isa.info(),
            space: input.isa.info().default_space,
            taint_enabled: input.taint_enabled,
            sink_regs: &input.req.taint_sink_regs,
            sink_mem: &input.req.taint_sink_mem,
            user_sanitizer: input.user_sanitizer,
            enable_lsan: input.enable_lsan,
            sanitizer_trap: input.sanitizer_trap.as_deref(),
        },
    );

    Ok(EmuRunSummary {
        exit: input.exit_label,
        pc: format_hex_addr(pc.offset),
        icount,
        stdout: String::from_utf8_lossy(&inner.emu_stdout).into_owned(),
        stderr: String::from_utf8_lossy(&inner.emu_stderr).into_owned(),
        exit_code: inner.emu_exit_code,
        regs: reg_map,
        fidelity,
        ttd_active: inner.ttd.is_some(),
        jit_used: input.route_jit,
        smc_events: smc_count,
        trace_indirect_edges: inner.trace.indirect_edges().len(),
        jit_stats,
        strace,
        taint_sinks: obs.taint_sinks,
        sanitize: input.req.sanitize.clone(),
        alloc_hooks_installed: input.alloc_hooks_installed,
        sanitizer_findings: obs.sanitizer_findings,
        sanitizer_reports: obs.sanitizer_reports,
        violation_ring_dropped: obs.violation_ring_dropped,
        attack_report: match input.attack_report {
            Some(rep) => Some(serde_json::to_value(rep)?),
            None => None,
        },
        decode_problem_id: input.decode_problem_id,
    })
}

/// Execute `req` inside `inner`.
pub(crate) fn run_emu(
    inner: &mut SessionInner,
    req: EmuRunRequest,
) -> Result<EmuRunSummary, AgentError> {
    let _span =
        tracing::debug_span!("emu_run", max_insns = req.max_insns, jit = req.use_jit).entered();
    let prepared = prepare_emu_run(inner, &req, false)?;
    let route_jit =
        req.use_jit && !req.record_ttd && !req.trace_enabled && !prepared.needs_tier0_obs;
    if route_jit && inner.jit.is_none() {
        inner.jit = Some(JitEngine::new(JitConfig::default())?);
    }
    let exit = if route_jit {
        let emu = inner.emu.as_mut().ok_or(AgentError::NoEmulator)?;
        let jit = inner.jit.as_mut().ok_or_else(|| {
            AgentError::InvalidArgument("JIT engine unexpectedly unavailable".to_string())
        })?;
        jit.run(emu, prepared.max_insns)?
    } else if req.record_ttd {
        run_emu_ttd(inner, prepared.max_insns)?
    } else {
        let emu = inner.emu.as_mut().ok_or(AgentError::NoEmulator)?;
        emu.run_with_trace(prepared.max_insns, &mut inner.trace)
    };
    let sanitizer_trap = matches!(&exit, EmuExit::SanitizerTrap { .. }).then(|| exit.to_string());
    let decode_problem_id = crate::fixup::record_emu_exit_problem(inner, &exit, "emu");
    let exit_label = exit.to_string();
    let mut summary = finalize_emu_run(
        inner,
        FinalizeEmuInput {
            req: &req,
            isa: &prepared.isa,
            exit_label: exit_label.clone(),
            sanitizer_trap,
            route_jit,
            taint_enabled: prepared.taint_enabled,
            enable_lsan: prepared.enable_lsan,
            alloc_hooks_installed: prepared.alloc_hooks_installed,
            user_sanitizer: prepared.user_sanitizer.as_ref(),
            attack_report: None,
            decode_problem_id,
        },
    )?;
    summary.attack_report = match finish_emu_attack(inner, &prepared, &req, &exit_label)? {
        Some(rep) => Some(serde_json::to_value(rep)?),
        None => None,
    };
    Ok(summary)
}

fn canonical_summary_regs(arch: ArchId) -> &'static [&'static str] {
    match arch {
        ArchId::X86_64 => &[
            "RAX", "RBX", "RCX", "RDX", "RSI", "RDI", "RBP", "RSP", "R8", "R9", "RIP",
        ],
        ArchId::X86 => &[
            "EAX", "EBX", "ECX", "EDX", "ESI", "EDI", "EBP", "ESP", "EIP",
        ],
        ArchId::Aarch64 => &["x0", "x1", "x2", "x3", "x4", "x29", "x30", "sp", "pc"],
        ArchId::Arm | ArchId::Thumb => &["r0", "r1", "r2", "r3", "sp", "lr", "pc"],
        ArchId::Riscv64 | ArchId::Riscv32 => {
            &["ra", "sp", "a0", "a1", "a2", "a3", "t0", "t1", "pc"]
        }
        _ => &[],
    }
}

/// Create, restore, or list named CoW emulator snapshots.
pub(crate) fn emu_snapshot_op(
    inner: &mut SessionInner,
    action: &str,
    name: Option<&str>,
) -> Result<EmuSnapshotDto, AgentError> {
    match action {
        "create" => {
            let snap_name = name.filter(|n| !n.trim().is_empty()).ok_or_else(|| {
                AgentError::InvalidArgument("snapshot `name` required".to_string())
            })?;
            let emu = inner.emu.as_mut().ok_or(AgentError::NoEmulator)?;
            let icount = emu.icount();
            let pc = emu.pc();
            let snap = emu.snapshot();
            let replaced = inner
                .snapshots
                .insert(snap_name.to_string(), snap)
                .is_some();
            Ok(EmuSnapshotDto::Create {
                name: snap_name.to_string(),
                replaced,
                icount,
                pc: format_hex_addr(pc.offset),
            })
        }
        "restore" => {
            let snap_name = name.filter(|n| !n.trim().is_empty()).ok_or_else(|| {
                AgentError::InvalidArgument("snapshot `name` required".to_string())
            })?;
            let snap = inner
                .snapshots
                .get(snap_name)
                .ok_or_else(|| AgentError::NotFound {
                    kind: "snapshot",
                    id: snap_name.to_string(),
                })?
                .clone();
            let emu = inner.emu.as_mut().ok_or(AgentError::NoEmulator)?;
            emu.restore(&snap);
            if let Some(ref mut jit) = inner.jit {
                let _flushed = jit.flush()?;
            }
            Ok(EmuSnapshotDto::Restore {
                name: snap_name.to_string(),
                icount: emu.icount(),
                pc: format_hex_addr(emu.pc().offset),
            })
        }
        "list" => {
            let names: Vec<String> = inner.snapshots.keys().cloned().collect();
            Ok(EmuSnapshotDto::List {
                count: names.len(),
                snapshots: names,
            })
        }
        other => Err(AgentError::InvalidArgument(format!(
            "unknown emu_snapshot action `{other}` (expected create|restore|list)"
        ))),
    }
}

/// Perform `seek`, `reverse_step`, or `reverse_watchpoint` on the active [`TtdSession`].
pub(crate) fn ttd_seek_op(
    inner: &mut SessionInner,
    action: &str,
    icount: Option<u64>,
    count: Option<u64>,
    addr: Option<Address>,
    size: Option<u64>,
    is_write: bool,
) -> Result<TtdSeekDto, AgentError> {
    let emu = inner.emu.as_mut().ok_or(AgentError::NoEmulator)?;
    let ttd = inner.ttd.as_mut().ok_or(AgentError::NoTtdSession)?;
    match action {
        "seek" => {
            let target_icount = icount.ok_or_else(|| {
                AgentError::InvalidArgument("`icount` required for seek".to_string())
            })?;
            let exit = ttd.seek(emu, TtdCursor::at_icount(target_icount))?;
            Ok(TtdSeekDto::Seek {
                icount: emu.icount(),
                pc: format_hex_addr(emu.pc().offset),
                min_icount: ttd.min_cursor().icount,
                max_icount: ttd.max_cursor().icount,
                exit: exit.to_string(),
            })
        }
        "reverse_step" => {
            let n = count.unwrap_or(1);
            let exit = ttd.reverse_step(emu, n)?;
            Ok(TtdSeekDto::ReverseStep {
                count: n,
                icount: emu.icount(),
                pc: format_hex_addr(emu.pc().offset),
                exit: exit.to_string(),
            })
        }
        "reverse_watchpoint" => {
            let target = addr.ok_or_else(|| {
                AgentError::InvalidArgument("`addr` required for reverse_watchpoint".to_string())
            })?;
            let sz = size.unwrap_or(1).max(1);
            let hit = ttd.reverse_watchpoint(emu, target, sz, is_write)?;
            Ok(TtdSeekDto::ReverseWatchpoint {
                addr: format_hex_addr(target.offset),
                size: sz,
                is_write,
                hit: hit.is_some(),
                hit_icount: hit.map(|c| c.icount),
                icount: emu.icount(),
                pc: format_hex_addr(emu.pc().offset),
            })
        }
        other => Err(AgentError::InvalidArgument(format!(
            "unknown ttd_seek action `{other}` (expected seek|reverse_step|reverse_watchpoint)"
        ))),
    }
}

/// Commit recorded dynamic trace (SMC bytes, indirect edges, executed ranges) into `ProgramDb`.
pub(crate) fn commit_symbiosis(
    inner: &mut SessionInner,
    clear_trace: bool,
) -> Result<(RevisionId, usize, usize, usize), AgentError> {
    let db = inner.db.as_mut().ok_or(AgentError::NoProjectLoaded)?;
    let smc_pages = inner.trace.smc_pages().len();
    let indirect_edges = inner.trace.indirect_edges().len();
    let executed_ranges = inner.trace.executed_block_ranges().len();
    let rev = inner.trace.commit_to_program_db(db)?;
    if clear_trace {
        inner.trace.clear();
    }
    Ok((rev, smc_pages, indirect_edges, executed_ranges))
}

fn default_virtio_gpu_base(board: &str) -> u64 {
    match board {
        "aarch64_virt" | "aarch64_virt_el2" | "arm_virt" | "dual_chip_soc" => 0x0a01_4000,
        "riscv64_virt" => 0x1000_5000,
        "x86_64_pc" => 0xf001_4000,
        _ => 0x6200_0000,
    }
}

/// Read the latest [`gndli_system::VirtioGpu`] framebuffer attached to `chip_id` of `machine`, if any.
pub(crate) fn read_chip_virtio_gpu(
    machine: &gndli_system::Machine,
    chip_id: gndli_system::ChipId,
) -> Option<GpuFrame> {
    let chip = machine.chip(chip_id)?;
    for mapping in chip.bus().mappings_info() {
        if let Some(mmio) = chip
            .bus()
            .device_as::<gndli_system::VirtioMmio>(mapping.base)
            && let Some(gpu) = mmio.device_as::<gndli_system::VirtioGpu>()
        {
            return Some(GpuFrame {
                width: gpu.width(),
                height: gpu.height(),
                rgba: gpu.framebuffer().to_vec(),
            });
        }
    }
    None
}

/// Read the latest [`gndli_system::VirtioGpu`] framebuffer attached to `ChipId(0)` of `machine`, if any.
pub(crate) fn read_machine_virtio_gpu(machine: &gndli_system::Machine) -> Option<GpuFrame> {
    read_chip_virtio_gpu(machine, gndli_system::ChipId(0))
}

pub(crate) fn read_machine_virtio_gpu_flush_count(machine: &gndli_system::Machine) -> Option<u64> {
    let chip = machine.chip(gndli_system::ChipId(0))?;
    for mapping in chip.bus().mappings_info() {
        if let Some(mmio) = chip
            .bus()
            .device_as::<gndli_system::VirtioMmio>(mapping.base)
            && let Some(gpu) = mmio.device_as::<gndli_system::VirtioGpu>()
        {
            return Some(gpu.flush_count());
        }
    }
    None
}

/// Structured inputs for constructing a [`SysBootSummary`] across `Machine` and `ParallelMttcg`.
pub(crate) struct SysSummaryParts<'a> {
    pub(crate) board: String,
    pub(crate) exit: String,
    pub(crate) quanta_executed: u64,
    pub(crate) sim_time_ps: u128,
    pub(crate) chip_insns: BTreeMap<u16, u64>,
    pub(crate) uart: String,
    pub(crate) coproc_uart: Option<String>,
    pub(crate) fidelity: &'a gndli_system::FidelityReport,
    pub(crate) ttd_supported: bool,
    pub(crate) jit_used: bool,
    pub(crate) state_digest: String,
    pub(crate) plugins_loaded: Vec<String>,
    pub(crate) decode_problem_id: Option<u64>,
}

/// Serialize fidelity fields and assemble a [`SysBootSummary`].
pub(crate) fn build_sys_boot_summary(parts: SysSummaryParts<'_>) -> SysBootSummary {
    let valid_poc = parts.fidelity.valid_for_memory_corruption_poc();
    let fidelity_dto = SysFidelityDto {
        hits: parts.fidelity.hits(),
        total_hits: parts.fidelity.total_hits(),
        worst_fidelity: parts.fidelity.worst_fidelity().map(|f| f.to_string()),
        stub_overrides: parts.fidelity.stub_overrides.clone(),
    };
    // HYGIENE: compat wrapper removed in w13-mcp-typed
    let fidelity_val = serde_json::to_value(fidelity_dto).unwrap_or(Value::Null);
    SysBootSummary {
        board: parts.board,
        exit: parts.exit,
        quanta_executed: parts.quanta_executed,
        sim_time_ps: parts.sim_time_ps,
        chip_insns: parts.chip_insns,
        uart: parts.uart,
        coproc_uart: parts.coproc_uart,
        fidelity: fidelity_val,
        valid_for_memory_corruption_poc: valid_poc,
        ttd_supported: parts.ttd_supported,
        jit_used: parts.jit_used,
        state_digest: parts.state_digest,
        plugins_loaded: parts.plugins_loaded,
        attack_report: None,
        decode_problem_id: parts.decode_problem_id,
        ttd_checkpoints: None,
    }
}

/// Collect UART/fidelity output, persist `machine` onto `inner`, and build [`SysBootSummary`].
pub(crate) fn finalize_sys_boot(
    inner: &mut SessionInner,
    board: String,
    use_jit: bool,
    mut machine: gndli_system::Machine,
    plugins_loaded: Vec<String>,
    report: &gndli_system::RunReport,
) -> SysBootSummary {
    let decode_problem_id =
        crate::fixup::record_sys_exit_problem(inner, &mut machine, &report.exit);
    let (uart, coproc_uart) = collect_board_uart(&machine, &board);
    let chip_insns: BTreeMap<u16, u64> = report
        .chip_insns
        .iter()
        .map(|(cid, &n)| (cid.0, n))
        .collect();
    let summary = build_sys_boot_summary(SysSummaryParts {
        board: board.clone(),
        exit: format!("{:?}", report.exit),
        quanta_executed: report.quanta_executed,
        sim_time_ps: report.sim_time.as_ps(),
        chip_insns,
        uart,
        coproc_uart,
        fidelity: &report.fidelity,
        ttd_supported: report.ttd_supported,
        jit_used: use_jit,
        state_digest: encode_hex(&report.state_digest),
        plugins_loaded,
        decode_problem_id,
    });
    inner.machine = Some(machine);
    inner.machine_board = Some(board);
    summary
}

/// Boot one of the full-system board presets and execute `req.quanta` quanta.
pub(crate) fn run_sys_boot(
    inner: &mut SessionInner,
    req: SysBootRequest,
) -> Result<SysBootSummary, AgentError> {
    run_sys_boot_with_display(inner, req, None, |_| {})
}

/// Boot a full-system board preset with an optional [`SysGpuSpec`] attached and invoke `on_frame`
/// whenever a new `RESOURCE_FLUSH` produces an updated framebuffer.
pub(crate) fn run_sys_boot_with_display<F>(
    inner: &mut SessionInner,
    req: SysBootRequest,
    gpu: Option<SysGpuSpec>,
    mut on_frame: F,
) -> Result<SysBootSummary, AgentError>
where
    F: FnMut(&GpuFrame),
{
    crate::session_sys_safe::check_sys_request_sandbox(&req, inner.sandbox_mode)?;
    let attack_mode = SysAttackMode::parse_optional(req.attack.as_deref())?;
    let parsed_mode = crate::session_sys::validate_sys_boot_request(&req)?;
    let ram_bytes = crate::session_sys_safe::resolve_sys_ram_bytes(&req, inner.sandbox_mode)?;
    if parsed_mode.use_mttcg {
        if gpu.is_some() || attack_mode.is_some() {
            return Err(AgentError::InvalidArgument(
                "exec_mode `mttcg` cannot be combined with `gpu` or `attack` modes".to_string(),
            ));
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            return Ok(crate::session_sys_mttcg::run_sys_boot_mttcg(
                inner,
                req,
                parsed_mode.boot_el2,
                None,
            )?
            .summary);
        }
        #[cfg(target_arch = "wasm32")]
        {
            return Err(AgentError::Unsupported(
                "exec_mode `mttcg` requires a native host build with OS threads".to_string(),
            ));
        }
    }
    let quanta = req.quanta.clamp(1, 10_000);
    let (mut machine, default_load, is_dual) =
        crate::session_sys_safe::build_board_machine_with_ram(
            inner,
            &req.board,
            req.use_jit,
            ram_bytes,
        )?;
    let plugins_loaded =
        crate::session_sys::attach_board_plugins(&mut machine, &req.board, &req.plugins)?;
    crate::session_sys_safe::attach_sys_host_devices(&mut machine, &req, inner.sandbox_mode)?;
    if let Some(spec) = gpu {
        let slots = crate::session_sys::board_virtio_slots(&req.board);
        let base = spec
            .mmio_base
            .unwrap_or_else(|| default_virtio_gpu_base(&req.board));
        gndli_system::attach_virtio_gpu(
            &mut machine,
            gndli_system::ChipId(0),
            base,
            slots.gpu_irq,
            spec.width.max(1),
            spec.height.max(1),
        )?;
    }
    load_board_images(&mut machine, &req, default_load, is_dual)?;
    let pre_snap = if attack_mode.is_some() {
        Some(machine.snapshot()?)
    } else {
        None
    };
    let sys_attack_probe = install_sys_attack_probe(attack_mode, &mut machine);

    let mut exit_override = None;
    let mut ttd_checkpoints = None;
    let report = if gpu.is_some() {
        let mut last_flush = read_machine_virtio_gpu_flush_count(&machine).unwrap_or(0);
        let mut executed = 0u64;
        let mut last_rep = machine.run_quanta(1)?;
        executed = executed.saturating_add(last_rep.quanta_executed.max(1));
        let mut check_flush = |m: &gndli_system::Machine, last: &mut u64| {
            if let Some(fc) = read_machine_virtio_gpu_flush_count(m)
                && fc > *last
                && let Some(frame) = read_machine_virtio_gpu(m)
            {
                *last = fc;
                on_frame(&frame);
            }
        };
        check_flush(&machine, &mut last_flush);
        while executed < quanta && matches!(last_rep.exit, gndli_system::SysExit::QuantumLimit) {
            let step = machine.run_quanta(1)?;
            executed = executed.saturating_add(step.quanta_executed.max(1));
            for (cid, &n) in &step.chip_insns {
                *last_rep.chip_insns.entry(*cid).or_insert(0) += n;
            }
            last_rep.quanta_executed = executed;
            last_rep.sim_time = step.sim_time;
            last_rep.exit = step.exit;
            last_rep.state_digest = step.state_digest;
            last_rep.fidelity = step.fidelity;
            check_flush(&machine, &mut last_flush);
        }
        last_rep
    } else {
        let bounded = crate::session_sys_safe::run_machine_bounded(
            &mut machine,
            quanta,
            req.max_steps,
            req.timeout_ms,
            req.record_ttd,
        )?;
        exit_override = bounded.exit_override;
        ttd_checkpoints = bounded.ttd_checkpoints;
        bounded.report
    };
    let attack_report = run_sys_attack_if_enabled(
        attack_mode,
        sys_attack_probe.as_ref(),
        pre_snap.as_ref(),
        &mut machine,
        &req.board,
        quanta,
    )?;
    let mut summary = finalize_sys_boot(
        inner,
        req.board,
        req.use_jit,
        machine,
        plugins_loaded,
        &report,
    );
    if let Some(ov) = exit_override {
        summary.exit = ov;
    }
    summary.ttd_checkpoints = ttd_checkpoints;
    summary.attack_report = match attack_report {
        Some(rep) => Some(serde_json::to_value(rep)?),
        None => None,
    };
    Ok(summary)
}

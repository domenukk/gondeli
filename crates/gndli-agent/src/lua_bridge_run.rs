// SPDX-License-Identifier: MIT OR Apache-2.0
//! Session execution runners for [`crate::lua_bridge`] (`emu_run_with_lua`, `sys_boot_with_lua`).

use std::sync::Arc;

use gndli_emu::DefaultUserOpHandler;
use gndli_jit::{JitConfig, JitEngine};
use gndli_lua::{LuaErrorSlot, install_lua_userop_overlay};
use gndli_system::ChipId;

use crate::codec::format_hex_addr;
use crate::error::AgentError;
use crate::lua_bridge::{
    HookRunOutcome, LoadedLuaScript, LuaEmuRunOutcome, LuaHookStop, LuaSysBootOutcome,
    check_lua_sandbox, configure_jit_for_lua_userops, ensure_secure_interpreter_only,
    map_lua_error, prepare_secure_lua_config,
};
use crate::session::{ProjectSession, SessionInner};
use crate::session_emu::{
    EmuRunRequest, FinalizeEmuInput, SysBootRequest, finalize_emu_run, finalize_sys_boot,
    new_shared_linux_env, prepare_emu_run, run_emu_ttd,
};
use crate::session_emu_attack::{SysAttackMode, finish_emu_attack};
use crate::session_emu_obs::{CompositeCodeInjector, SharedUserSanitizer};
use crate::session_sys::{attach_board_plugins, load_board_images, validate_sys_boot_request};
use crate::session_sys_safe::{
    attach_sys_host_devices, build_board_machine_with_ram, check_sys_request_sandbox,
    resolve_sys_ram_bytes, run_machine_bounded,
};

fn drain_injector_error(slot: Option<&LuaErrorSlot>) -> Option<String> {
    let slot = slot?;
    match slot.take_last_error() {
        Ok(Some(err)) => Some(err.to_string()),
        Ok(None) => None,
        Err(err) => Some(err.to_string()),
    }
}

struct EmuLuaCleanupGuard<'a> {
    inner: &'a mut SessionInner,
    has_userops: bool,
    code_injector_attached: bool,
    syscall_handler_attached: bool,
    has_strace: bool,
    prev_jit_intercept_mask: Option<u16>,
}

impl Drop for EmuLuaCleanupGuard<'_> {
    fn drop(&mut self) {
        if let Some(ref mut emu) = self.inner.emu {
            if self.has_userops {
                emu.set_user_op_handler(Box::new(DefaultUserOpHandler));
            }
            if self.code_injector_attached {
                emu.set_code_injector(None);
            }
            if self.syscall_handler_attached {
                let restore_linux = self.inner.linux_env.as_ref().map(|env| {
                    let strace = self.has_strace.then(|| Arc::clone(&self.inner.strace_log));
                    new_shared_linux_env(Arc::clone(env), strace)
                });
                emu.set_syscall_handler(restore_linux);
            }
        }
        if let Some(prev_mask) = self.prev_jit_intercept_mask
            && let Some(ref mut jit) = self.inner.jit
        {
            jit.set_intercept_mask(prev_mask);
            let _epoch = jit.bump_callother_epoch();
        }
    }
}

pub(crate) fn run_emu_with_lua_inner(
    inner: &mut SessionInner,
    req: EmuRunRequest,
    script: &LoadedLuaScript,
) -> Result<LuaEmuRunOutcome, AgentError> {
    check_lua_sandbox(inner.sandbox_mode, script.is_trusted())?;
    ensure_secure_interpreter_only(script.engine(), inner.sandbox_mode)?;
    if script.has_peripheral() {
        return Err(AgentError::InvalidArgument(
            "Lua peripheral scripts (`on_read`/`on_write`) require `gndli sys --lua-script`"
                .to_string(),
        ));
    }
    if req.record_ttd && script.hook_count() > 0 {
        return Err(AgentError::Unsupported(
            "Lua code/range/block hooks cannot be combined with `--record-ttd`".to_string(),
        ));
    }

    let prepared = prepare_emu_run(inner, &req, true)?;
    let userop_handler = script.build_userop_handler()?;
    let has_userops = userop_handler.is_some();
    let code_injector = script.build_code_injector()?;
    let injector_error_slot = code_injector.as_ref().map(|inj| inj.error_slot());
    let code_injector_attached = code_injector.is_some();
    let linux_fallback = inner.linux_env.as_ref().map(|env| {
        let strace = req.strace.as_ref().map(|_| Arc::clone(&inner.strace_log));
        new_shared_linux_env(Arc::clone(env), strace)
    });
    let syscall_handler = script.build_syscall_handler(linux_fallback)?;
    let syscall_handler_attached = syscall_handler.is_some();
    let mut hooks = script.build_hook_registry()?;

    let mut guard = EmuLuaCleanupGuard {
        inner,
        has_userops,
        code_injector_attached,
        syscall_handler_attached,
        has_strace: req.strace.is_some(),
        prev_jit_intercept_mask: None,
    };
    {
        let emu = guard.inner.emu.as_mut().ok_or(AgentError::NoEmulator)?;
        if let Some(uop) = userop_handler {
            emu.set_user_op_handler(Box::new(uop));
        }
        if let Some(inj) = code_injector {
            let mut boxed: Box<dyn gndli_emu::CodeInjector> = Box::new(inj);
            if let Some(ref probe) = prepared.attack_probe {
                boxed = Box::new(CompositeCodeInjector::new(probe.to_injector(), boxed));
            }
            if let Some(ref suite) = prepared.user_sanitizer {
                boxed = Box::new(CompositeCodeInjector::new(
                    Box::new(SharedUserSanitizer(Arc::clone(suite))),
                    boxed,
                ));
            }
            emu.set_code_injector(Some(boxed));
        }
        if let Some(sh) = syscall_handler {
            emu.set_syscall_handler(Some(Box::new(sh)));
        }
    }

    let hooks_allow_jit = hooks.is_none() || script.all_hooks_are_exact_address();
    let lua_blocks_jit = !hooks_allow_jit || code_injector_attached;
    let route_jit = req.use_jit
        && !req.record_ttd
        && !req.trace_enabled
        && !prepared.needs_tier0_obs
        && !lua_blocks_jit;
    if route_jit && guard.inner.jit.is_none() {
        guard.inner.jit = Some(JitEngine::new(JitConfig::default())?);
    }
    if route_jit
        && has_userops
        && let Some(ref mut jit) = guard.inner.jit
    {
        guard.prev_jit_intercept_mask = Some(jit.intercept_mask());
        let _epoch = configure_jit_for_lua_userops(jit);
    }

    let mut stopped_by_hook = None;
    let mut sanitizer_trap: Option<String> = None;
    let mut decode_problem_id: Option<u64> = None;
    let exit_label = if let Some(ref mut registry) = hooks {
        let emu = guard.inner.emu.as_mut().ok_or(AgentError::NoEmulator)?;
        let hook_outcome = if route_jit {
            let jit = guard.inner.jit.as_mut().ok_or_else(|| {
                AgentError::InvalidArgument("JIT engine unexpectedly unavailable".to_string())
            })?;
            registry
                .run_jit(emu, jit, prepared.max_insns)
                .map_err(map_lua_error)?
        } else {
            registry
                .run(emu, prepared.max_insns)
                .map_err(map_lua_error)?
        };
        match hook_outcome {
            HookRunOutcome::Completed(exit) => {
                if matches!(&exit, gndli_emu::EmuExit::SanitizerTrap { .. }) {
                    sanitizer_trap = Some(exit.to_string());
                }
                decode_problem_id =
                    crate::fixup::record_emu_exit_problem(guard.inner, &exit, "emu");
                exit.to_string()
            }
            HookRunOutcome::StoppedByHook { hook, addr } => {
                let hex = format_hex_addr(addr.offset);
                stopped_by_hook = Some(LuaHookStop {
                    hook_id: hook.raw(),
                    addr: hex.clone(),
                });
                format!("stopped by Lua hook #{} at {hex}", hook.raw())
            }
        }
    } else if route_jit {
        let emu = guard.inner.emu.as_mut().ok_or(AgentError::NoEmulator)?;
        let jit = guard.inner.jit.as_mut().ok_or_else(|| {
            AgentError::InvalidArgument("JIT engine unexpectedly unavailable".to_string())
        })?;
        let exit = jit.run(emu, prepared.max_insns)?;
        if matches!(&exit, gndli_emu::EmuExit::SanitizerTrap { .. }) {
            sanitizer_trap = Some(exit.to_string());
        }
        decode_problem_id = crate::fixup::record_emu_exit_problem(guard.inner, &exit, "emu");
        exit.to_string()
    } else if req.record_ttd {
        let exit = run_emu_ttd(guard.inner, prepared.max_insns)?;
        if matches!(&exit, gndli_emu::EmuExit::SanitizerTrap { .. }) {
            sanitizer_trap = Some(exit.to_string());
        }
        decode_problem_id = crate::fixup::record_emu_exit_problem(guard.inner, &exit, "emu");
        exit.to_string()
    } else {
        let emu = guard.inner.emu.as_mut().ok_or(AgentError::NoEmulator)?;
        let exit = emu.run_with_trace(prepared.max_insns, &mut guard.inner.trace);
        if matches!(&exit, gndli_emu::EmuExit::SanitizerTrap { .. }) {
            sanitizer_trap = Some(exit.to_string());
        }
        decode_problem_id = crate::fixup::record_emu_exit_problem(guard.inner, &exit, "emu");
        exit.to_string()
    };

    let mut summary = finalize_emu_run(
        guard.inner,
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
    summary.attack_report = match finish_emu_attack(guard.inner, &prepared, &req, &exit_label)? {
        Some(rep) => Some(serde_json::to_value(rep)?),
        None => None,
    };
    drop(guard);
    let code_injector_error = drain_injector_error(injector_error_slot.as_ref());
    let mut lua = script.finish_report(
        None,
        None,
        stopped_by_hook,
        code_injector_attached,
        syscall_handler_attached,
    )?;
    lua.code_injector_error = code_injector_error;
    Ok(LuaEmuRunOutcome { summary, lua })
}

pub(crate) fn run_sys_boot_with_lua_inner(
    inner: &mut SessionInner,
    req: SysBootRequest,
    script: &LoadedLuaScript,
    san_cfg: Option<gndli_system::sys_sanitizers::SysSanitizerConfig>,
) -> Result<LuaSysBootOutcome, AgentError> {
    check_sys_request_sandbox(&req, inner.sandbox_mode)?;
    if SysAttackMode::parse_optional(req.attack.as_deref())?.is_some() {
        return Err(AgentError::InvalidArgument(
            "--attack cannot be combined with Lua scripts in `sys_boot`".to_string(),
        ));
    }
    check_lua_sandbox(inner.sandbox_mode, script.is_trusted())?;
    ensure_secure_interpreter_only(script.engine(), inner.sandbox_mode)?;
    if script.hook_count() > 0 {
        return Err(AgentError::Unsupported(
            "Lua code/range/block hooks are supported in `gndli emu --lua-script`; `gndli sys --lua-script` supports `on_read`/`on_write` peripherals, `gndli.on_userop`, `on_insn`/`on_edge`/`on_mem_read`/`on_mem_write`/`on_fault`, and `on_syscall`"
                .to_string(),
        ));
    }

    let _boot_el2 = validate_sys_boot_request(&req)?;
    let ram_bytes = resolve_sys_ram_bytes(&req, inner.sandbox_mode)?;
    let active_san = san_cfg.filter(|c| c.any_enabled());
    let has_san_hooks = active_san
        .is_some_and(|c| c.kasan.is_some() || c.kmsan_max_reports.is_some() || c.ktsan.is_some());
    let wants_kmemleak = active_san.is_some_and(|c| c.kmemleak_ptr_bytes.is_some());
    let effective_jit = req.use_jit && !script.has_code_injector() && !has_san_hooks;
    let quanta = req.quanta.clamp(1, 10_000);
    let (mut machine, default_load, is_dual) =
        build_board_machine_with_ram(inner, &req.board, effective_jit, ram_bytes)?;
    let plugins_loaded = attach_board_plugins(&mut machine, &req.board, &req.plugins)?;
    attach_sys_host_devices(&mut machine, &req, inner.sandbox_mode)?;
    load_board_images(&mut machine, &req, default_load, is_dual)?;

    let userop_handler = script.build_userop_handler()?;
    let code_injector = script.build_code_injector()?;
    let injector_error_slot = code_injector.as_ref().map(|inj| inj.error_slot());
    let code_injector_attached = code_injector.is_some();
    let syscall_handler = script.build_syscall_handler(None)?;
    let syscall_handler_attached = syscall_handler.is_some();
    let built_periph = if script.has_peripheral() {
        let periph_cfg = prepare_secure_lua_config(script.config(), inner.sandbox_mode)?;
        script.build_peripheral(&req.board, periph_cfg)?
    } else {
        None
    };
    let mut periph_descriptor = None;
    let mut periph_engine = None;

    let target_chip = ChipId(req.chip_id.unwrap_or(0));
    {
        let chip = machine.chip_mut(target_chip).ok_or_else(|| {
            AgentError::InvalidArgument(format!(
                "board `{}` missing ChipId({})",
                req.board, target_chip.0
            ))
        })?;
        if let Some(uop) = userop_handler {
            // Preserve the chip's live `SysUserOpHandler` + `PrivGuard` via the overlay wrapper.
            install_lua_userop_overlay(chip, uop);
            if let Some(jit) = chip.jit_mut() {
                let _epoch = configure_jit_for_lua_userops(jit);
            }
        }
        if let Some(inj) = code_injector {
            chip.set_code_injector(Some(Box::new(inj)));
        }
        if let Some(sh) = syscall_handler {
            chip.emu_mut().set_syscall_handler(Some(Box::new(sh)));
        }
        if let Some(bp) = built_periph {
            let base = bp.peripheral.base();
            chip.map_peripheral(base, Box::new(bp.peripheral))?;
            periph_descriptor = Some(bp.descriptor);
            periph_engine = Some(bp.engine);
        }
    }
    if let Some(cfg) = active_san {
        let _suite = machine.enable_sanitizers(cfg);
    }

    let bounded = run_machine_bounded(
        &mut machine,
        quanta,
        req.max_steps,
        req.timeout_ms,
        req.record_ttd,
    )?;
    if wants_kmemleak {
        let _scans = machine.scan_kmemleak_all()?;
    }
    let sanitizers = if active_san.is_some() {
        Some(machine.sanitizer_report()?.unwrap_or_default())
    } else {
        None
    };
    let code_injector_error = drain_injector_error(injector_error_slot.as_ref());
    let mut summary = finalize_sys_boot(
        inner,
        req.board,
        effective_jit,
        machine,
        plugins_loaded,
        &bounded.report,
    );
    if let Some(exit_override) = bounded.exit_override {
        summary.exit = exit_override;
    }
    summary.ttd_checkpoints = bounded.ttd_checkpoints;
    let mut lua = script.finish_report(
        periph_descriptor,
        periph_engine.as_ref(),
        None,
        code_injector_attached,
        syscall_handler_attached,
    )?;
    lua.code_injector_error = code_injector_error;
    Ok(LuaSysBootOutcome {
        summary,
        lua,
        sanitizers,
    })
}

impl ProjectSession {
    /// Run `emu_run` with a sandboxed [`LoadedLuaScript`] attached.
    ///
    /// Rejects [`crate::SandboxMode::Secure`] unless `script` was constructed with `trusted = true`.
    pub fn emu_run_with_lua(
        &self,
        req: EmuRunRequest,
        script: &LoadedLuaScript,
    ) -> Result<LuaEmuRunOutcome, AgentError> {
        let mut inner = self.lock()?;
        run_emu_with_lua_inner(&mut inner, req, script)
    }

    /// Boot a full-system board preset with a sandboxed [`LoadedLuaScript`] attached.
    ///
    /// Rejects [`crate::SandboxMode::Secure`] unless `script` was constructed with `trusted = true`.
    pub fn sys_boot_with_lua(
        &self,
        req: SysBootRequest,
        script: &LoadedLuaScript,
    ) -> Result<LuaSysBootOutcome, AgentError> {
        let mut inner = self.lock()?;
        run_sys_boot_with_lua_inner(&mut inner, req, script, None)
    }

    /// Boot a full-system board preset with both a sandboxed [`LoadedLuaScript`] and kernel
    /// sanitizers (`KASAN`/`KMSAN`/`KTSAN`/`kmemleak`) attached.
    pub fn sys_boot_with_lua_and_sanitizers(
        &self,
        req: SysBootRequest,
        script: &LoadedLuaScript,
        san_cfg: gndli_system::sys_sanitizers::SysSanitizerConfig,
    ) -> Result<LuaSysBootOutcome, AgentError> {
        let mut inner = self.lock()?;
        run_sys_boot_with_lua_inner(&mut inner, req, script, Some(san_cfg))
    }
}

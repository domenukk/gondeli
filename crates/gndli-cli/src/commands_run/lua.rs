// SPDX-License-Identifier: MIT OR Apache-2.0
//! Sandboxed Lua guest-hook wiring and composite code injector for `gndli run`.

#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};
#[cfg(all(feature = "lua", not(target_arch = "wasm32")))]
use std::time::{Duration, Instant};

use gndli_agent::SandboxMode;
use gndli_agent::gndli_emu::{
    CodeInjector, CpuState, EmuExit, Emulator, SharedSyscallHook, UntrustedLimits,
    UserSanitizerSuite,
};
use gndli_agent::gndli_sleigh::{DecodedInst, PcodeInst, PcodeOp};
#[cfg(feature = "lua")]
use gndli_agent::{
    LoadedLuaScript, LuaHookStop, LuaRunReport, format_hex_addr,
    lua_bridge::{HookRunOutcome, LuaCodeInjector, LuaHookRegistry},
};
use gndli_core::Address;

use crate::error::CliError;
use crate::obs::EmuObservabilityFlags;

#[cfg(feature = "lua")]
const HOOK_SLICE_INSNS: u64 = 16_384;

/// Composite [`CodeInjector`] combining optional dynamic sanitizers (`TSan4B` / `UBSan`) with
/// an optional sandboxed [`LuaCodeInjector`] (`on_insn`, `on_edge`, `on_mem_read`,
/// `on_mem_write`, `on_fault`).
pub(crate) struct CompositeRunInjector {
    suite: Option<Arc<Mutex<UserSanitizerSuite>>>,
    #[cfg(feature = "lua")]
    lua: Option<LuaCodeInjector>,
}

impl CompositeRunInjector {
    #[cfg(feature = "lua")]
    pub(crate) fn new(
        suite: Option<Arc<Mutex<UserSanitizerSuite>>>,
        lua: Option<LuaCodeInjector>,
    ) -> Option<Self> {
        if suite.is_none() && lua.is_none() {
            return None;
        }
        Some(Self { suite, lua })
    }

    #[cfg(not(feature = "lua"))]
    pub(crate) fn new(suite: Option<Arc<Mutex<UserSanitizerSuite>>>) -> Option<Self> {
        suite.map(|s| Self { suite: Some(s) })
    }
}

impl CodeInjector for CompositeRunInjector {
    fn on_insn_start(&mut self, addr: Address, decoded: &DecodedInst, cpu: &CpuState) {
        if let Some(ref suite) = self.suite
            && let Ok(mut g) = suite.lock()
        {
            g.on_insn_start(addr, decoded, cpu);
        }
        #[cfg(feature = "lua")]
        if let Some(ref mut lua) = self.lua {
            lua.on_insn_start(addr, decoded, cpu);
        }
    }

    fn on_edge(&mut self, from: Address, to: Address, is_indirect: bool) {
        if let Some(ref suite) = self.suite
            && let Ok(mut g) = suite.lock()
        {
            g.on_edge(from, to, is_indirect);
        }
        #[cfg(feature = "lua")]
        if let Some(ref mut lua) = self.lua {
            lua.on_edge(from, to, is_indirect);
        }
    }

    fn on_arith(&mut self, addr: Address, op: PcodeOp, lhs: u64, rhs: u64, width: u32) {
        if let Some(ref suite) = self.suite
            && let Ok(mut g) = suite.lock()
        {
            g.on_arith(addr, op, lhs, rhs, width);
        }
    }

    fn on_mem_read(&mut self, addr: Address, size: u32) {
        if let Some(ref suite) = self.suite
            && let Ok(mut g) = suite.lock()
        {
            g.on_mem_read(addr, size);
        }
        #[cfg(feature = "lua")]
        if let Some(ref mut lua) = self.lua {
            lua.on_mem_read(addr, size);
        }
    }

    fn on_mem_write(&mut self, addr: Address, size: u32) {
        if let Some(ref suite) = self.suite
            && let Ok(mut g) = suite.lock()
        {
            g.on_mem_write(addr, size);
        }
        #[cfg(feature = "lua")]
        if let Some(ref mut lua) = self.lua {
            lua.on_mem_write(addr, size);
        }
    }

    fn on_mem_read_atomic(&mut self, addr: Address, size: u32, is_atomic: bool) {
        if let Some(ref suite) = self.suite
            && let Ok(mut g) = suite.lock()
        {
            g.on_mem_read_atomic(addr, size, is_atomic);
        }
        #[cfg(feature = "lua")]
        if let Some(ref mut lua) = self.lua {
            lua.on_mem_read_atomic(addr, size, is_atomic);
        }
    }

    fn on_mem_write_atomic(&mut self, addr: Address, size: u32, is_atomic: bool) {
        if let Some(ref suite) = self.suite
            && let Ok(mut g) = suite.lock()
        {
            g.on_mem_write_atomic(addr, size, is_atomic);
        }
        #[cfg(feature = "lua")]
        if let Some(ref mut lua) = self.lua {
            lua.on_mem_write_atomic(addr, size, is_atomic);
        }
    }

    fn on_mem_fault(&mut self, pc: Address, addr: Address, size: u32, is_write: bool) {
        if let Some(ref suite) = self.suite
            && let Ok(mut g) = suite.lock()
        {
            g.on_mem_fault(pc, addr, size, is_write);
        }
        #[cfg(feature = "lua")]
        if let Some(ref mut lua) = self.lua {
            lua.on_mem_fault(pc, addr, size, is_write);
        }
    }

    fn take_pending_trap(&mut self) -> Option<EmuExit> {
        if let Some(ref suite) = self.suite
            && let Ok(mut g) = suite.lock()
            && let Some(trap) = g.take_pending_trap()
        {
            return Some(trap);
        }
        #[cfg(feature = "lua")]
        if let Some(ref mut lua) = self.lua
            && let Some(trap) = lua.take_pending_trap()
        {
            return Some(trap);
        }
        None
    }

    fn on_pcode_op(&mut self, addr: Address, inst: &PcodeInst, effective_addr: Option<Address>) {
        if let Some(ref suite) = self.suite
            && let Ok(mut g) = suite.lock()
        {
            g.on_pcode_op(addr, inst, effective_addr);
        }
    }
}

/// Prepared sandboxed Lua hooks for one `gndli run` invocation.
#[cfg(feature = "lua")]
pub(crate) struct PreparedRunLua {
    script: LoadedLuaScript,
    pub(crate) syscall_hook: Option<SharedSyscallHook>,
    pub(crate) hook_registry: Option<LuaHookRegistry>,
    pub(crate) code_injector: Option<LuaCodeInjector>,
    has_code_injector: bool,
    has_syscall_hook: bool,
    error_slot: Option<gndli_agent::gndli_lua::LuaErrorSlot>,
}

#[cfg(feature = "lua")]
impl PreparedRunLua {
    /// Load and validate Lua hooks from `obs`, enforcing `LuaSandbox::secure()` under `--secure`.
    pub(crate) fn load(
        obs: &EmuObservabilityFlags,
        sandbox: SandboxMode,
    ) -> Result<Option<Self>, CliError> {
        let Some(script) = crate::commands_v2::load_cli_lua_script(obs, false, sandbox)? else {
            return Ok(None);
        };
        let bridge = script.build_guest_hook_bridge()?;
        let has_syscall_hook = bridge.has_syscall_or_net_hooks();
        let syscall_hook = has_syscall_hook.then(|| bridge.into_shared_hook());
        let hook_registry = script.build_hook_registry()?;
        let code_injector = script
            .build_code_injector()?
            .map(|ci| ci.with_trap_on_error(true));
        let has_code_injector = code_injector.is_some();
        let error_slot = code_injector.as_ref().map(LuaCodeInjector::error_slot);
        Ok(Some(Self {
            script,
            syscall_hook,
            hook_registry,
            code_injector,
            has_code_injector,
            has_syscall_hook,
            error_slot,
        }))
    }

    /// Attach registered `gndli.on_userop` handlers (if any) onto `emu`.
    pub(crate) fn attach_userops(&self, emu: &mut Emulator) -> Result<(), CliError> {
        if let Some(handler) = self.script.build_userop_handler()? {
            emu.set_user_op_handler(Box::new(handler));
        }
        Ok(())
    }

    /// Finalize execution telemetry, captured `print(...)` output, and errors into [`LuaRunReport`].
    pub(crate) fn finish_report(
        &self,
        label: Option<String>,
        stopped_by_hook: Option<LuaHookStop>,
    ) -> Result<LuaRunReport, CliError> {
        let engine = self.script.engine();
        let execution_mode = format!(
            "{:?}",
            engine
                .execution_mode()
                .map_err(|e| CliError::runtime(format!("Lua execution mode: {e}")))?
        );
        let output = engine
            .take_output()
            .map_err(|e| CliError::runtime(format!("Lua output drain: {e}")))?;
        let code_injector_error = match self.error_slot.as_ref() {
            Some(slot) => slot
                .take_last_error()
                .map_err(|e| CliError::runtime(format!("Lua error slot: {e}")))?
                .map(|e| e.to_string()),
            None => None,
        };
        Ok(LuaRunReport {
            script: label,
            execution_mode,
            userops: self.script.userop_names(),
            hooks: self.script.hook_count(),
            code_injector: self.has_code_injector,
            code_injector_error,
            syscall_handler: self.has_syscall_hook,
            peripheral: None,
            stopped_by_hook,
            output,
            telemetry: engine.telemetry(),
        })
    }
}

/// Run `emu` through `registry` in bounded slices enforcing `limits.max_steps` and
/// `limits.timeout_ms`.
#[cfg(feature = "lua")]
pub(crate) fn run_hooks_bounded(
    registry: &mut LuaHookRegistry,
    emu: &mut Emulator,
    limits: &UntrustedLimits,
) -> Result<(EmuExit, Option<LuaHookStop>), CliError> {
    let start_icount = emu.icount();
    #[cfg(not(target_arch = "wasm32"))]
    let deadline = limits
        .timeout_ms
        .map(|ms| Instant::now() + Duration::from_millis(ms));
    let step_cap = limits.effective_step_budget();
    let mut ran = 0u64;

    loop {
        if let Some(cap) = step_cap
            && ran >= cap
        {
            return Ok((EmuExit::StepLimit, None));
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let (Some(dl), Some(ms)) = (deadline, limits.timeout_ms)
            && Instant::now() >= dl
        {
            return Ok((
                EmuExit::HostTrap(format!("timeout exceeded ({ms} ms)")),
                None,
            ));
        }
        #[cfg(target_arch = "wasm32")]
        if let (Some(ms), Some(wasm_cap)) = (limits.timeout_ms, limits.wasm_step_budget())
            && emu.icount().saturating_sub(start_icount) >= wasm_cap
        {
            return Ok((
                EmuExit::HostTrap(format!("timeout exceeded ({ms} ms wasm step budget)")),
                None,
            ));
        }

        let remaining = step_cap.map_or(HOOK_SLICE_INSNS, |cap| {
            cap.saturating_sub(ran).min(HOOK_SLICE_INSNS)
        });
        if remaining == 0 {
            return Ok((EmuExit::StepLimit, None));
        }
        let before = emu.icount();
        let outcome = registry
            .run(emu, remaining)
            .map_err(|e| CliError::runtime(format!("Lua hook execution failed: {e}")))?;
        let delta = emu.icount().saturating_sub(before).max(1);
        ran = ran.saturating_add(delta);
        match outcome {
            HookRunOutcome::Completed(EmuExit::StepLimit) => {
                if let Some(cap) = step_cap
                    && (ran >= cap || emu.icount().saturating_sub(start_icount) >= cap)
                {
                    return Ok((EmuExit::StepLimit, None));
                }
            }
            HookRunOutcome::Completed(exit) => return Ok((exit, None)),
            HookRunOutcome::StoppedByHook { hook, addr } => {
                return Ok((
                    EmuExit::Halted,
                    Some(LuaHookStop {
                        hook_id: hook.raw(),
                        addr: format_hex_addr(addr.offset),
                    }),
                ));
            }
        }
    }
}

#[cfg(not(feature = "lua"))]
pub(crate) fn check_no_lua_requested(
    obs: &EmuObservabilityFlags,
    sandbox: SandboxMode,
) -> Result<(), CliError> {
    if let Some(label) = obs.lua_label() {
        crate::commands_v2::check_lua_cli_allowed(&label, obs.lua_dir.is_some(), sandbox)?;
    }
    Ok(())
}

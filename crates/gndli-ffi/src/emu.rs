// SPDX-License-Identifier: MIT OR Apache-2.0
//! Safe `#![forbid(unsafe_code)]` standalone emulator wrapper and shared ISA cache for `gndli-ffi`.

#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use gndli_agent::SandboxMode;
use gndli_agent::gndli_emu::{
    CodeInjector, CpuState, DarwinUserEnv, DefaultUserOpHandler, EmuExit, EmuSnapshot, Emulator,
    LinuxUserEnv, MockNetEvent, NondetSource, SanitizerConfig, SoftMmu, SyscallHandler,
    SyscallKind, SyscallTraceEntry, UserOpContext, UserOpHandler, UserOpOutcome, Value,
    Win32UserEnv, run_emulator_with_limits, validate_width,
};
use gndli_agent::gndli_jit::{INTERCEPT_CALLOTHER, JitConfig, JitEngine, TierPolicy};
use gndli_agent::gndli_sleigh::{CompiledIsa, DecodedInst, IsaInfo, UserOpId};
#[cfg(feature = "lua")]
use gndli_agent::lua_bridge::LuaCodeInjector;
use gndli_core::{Address, ArchId, ShadowTagMode};

use crate::dto::{
    FfiJitStatsInitialized, FfiJitStatsUninitialized, FfiSanitizerOptions, encode_dto,
    parse_req_dto,
};
pub(crate) use crate::emu_support::{
    check_total_mapped_pages, decode_page_perms, load_isa_cached, validate_mem_range,
};
use crate::emu_user::FfiSafeModeState;
use crate::error::FfiError;
use crate::sandbox::{check_jit_allowed, global_sandbox_mode};

/// Marker prefix used to defer a syscall hook invocation until after the emulator mutex is dropped.
const SYSCALL_DEFER_TAG: &str = "__gndli_ffi_defer_syscall__";

/// Recorded single-instruction memory access delivered to an external mem hook.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MemHookEvent {
    /// Effective guest address.
    pub(crate) addr: u64,
    /// Access width in bytes.
    pub(crate) size: u32,
    /// `true` for store, `false` for load.
    pub(crate) is_write: bool,
}

/// Deferred syscall descriptor delivered outside the emulator mutex.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PendingSyscall {
    /// Instruction address that triggered the syscall.
    pub(crate) addr: u64,
    /// Encoded [`SyscallKind`] tag (`0..=4`).
    pub(crate) kind_code: u32,
    /// Trap vector / immediate (`0` for `Syscall`/`Ecall`).
    pub(crate) vector: u64,
}

/// Encode [`SyscallKind`] into `(kind_code, vector)`.
fn encode_syscall_kind(kind: SyscallKind) -> PendingSyscall {
    let (kind_code, vector) = match kind {
        SyscallKind::Syscall => (0, 0),
        SyscallKind::Swi(v) => (1, v),
        SyscallKind::Svc(v) => (2, v),
        SyscallKind::ArmSwi(v) => (3, v),
        SyscallKind::Ecall => (4, 0),
    };
    PendingSyscall {
        addr: 0,
        kind_code,
        vector,
    }
}

/// Lightweight [`CodeInjector`] capturing memory accesses for C mem hooks and optional Lua hooks.
pub(crate) struct FfiMemCapture {
    pub(crate) enabled: Arc<AtomicBool>,
    pub(crate) events: Arc<Mutex<Vec<MemHookEvent>>>,
    #[cfg(feature = "lua")]
    pub(crate) lua: Option<LuaCodeInjector>,
}

impl CodeInjector for FfiMemCapture {
    fn on_insn_start(&mut self, addr: Address, decoded: &DecodedInst, cpu: &CpuState) {
        #[cfg(feature = "lua")]
        if let Some(ref mut lua) = self.lua {
            lua.on_insn_start(addr, decoded, cpu);
        }
        #[cfg(not(feature = "lua"))]
        let _unused = (addr, decoded, cpu);
    }

    fn on_edge(&mut self, from: Address, to: Address, is_indirect: bool) {
        #[cfg(feature = "lua")]
        if let Some(ref mut lua) = self.lua {
            lua.on_edge(from, to, is_indirect);
        }
        #[cfg(not(feature = "lua"))]
        let _unused = (from, to, is_indirect);
    }

    fn on_mem_read(&mut self, addr: Address, size: u32) {
        if self.enabled.load(Ordering::Relaxed)
            && let Ok(mut guard) = self.events.lock()
        {
            guard.push(MemHookEvent {
                addr: addr.offset,
                size,
                is_write: false,
            });
        }
        #[cfg(feature = "lua")]
        if let Some(ref mut lua) = self.lua {
            lua.on_mem_read(addr, size);
        }
    }

    fn on_mem_write(&mut self, addr: Address, size: u32) {
        if self.enabled.load(Ordering::Relaxed)
            && let Ok(mut guard) = self.events.lock()
        {
            guard.push(MemHookEvent {
                addr: addr.offset,
                size,
                is_write: true,
            });
        }
        #[cfg(feature = "lua")]
        if let Some(ref mut lua) = self.lua {
            lua.on_mem_write(addr, size);
        }
    }

    fn on_mem_fault(&mut self, pc: Address, addr: Address, size: u32, is_write: bool) {
        #[cfg(feature = "lua")]
        if let Some(ref mut lua) = self.lua {
            lua.on_mem_fault(pc, addr, size, is_write);
        }
        #[cfg(not(feature = "lua"))]
        let _unused = (pc, addr, size, is_write);
    }

    fn take_pending_trap(&mut self) -> Option<EmuExit> {
        #[cfg(feature = "lua")]
        if let Some(ref mut lua) = self.lua {
            return lua.take_pending_trap();
        }
        None
    }
}

/// Captured guest stdio and optional Linux syscall / mock-network traces.
pub(crate) struct UserStdioAndTraces {
    pub(crate) stdout: Vec<u8>,
    pub(crate) stderr: Vec<u8>,
    pub(crate) mock_net_events: Vec<MockNetEvent>,
    pub(crate) syscalls: Vec<SyscallTraceEntry>,
}

/// Active user-mode environment attached to an [`FfiEmulator`].
#[derive(Clone)]
pub(crate) enum FfiUserEnv {
    Linux(Arc<Mutex<LinuxUserEnv>>),
    Win32(Arc<Mutex<Win32UserEnv>>),
    Darwin(Arc<Mutex<DarwinUserEnv>>),
}

impl FfiUserEnv {
    fn handle_syscall(
        &self,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        addr: Address,
        kind: SyscallKind,
        nondet: Option<&mut dyn NondetSource>,
    ) -> Result<Option<i32>, EmuExit> {
        match self {
            Self::Linux(arc) => arc
                .lock()
                .map_err(|_p| EmuExit::HostTrap("linux env lock poisoned".to_owned()))?
                .handle_syscall(cpu, mmu, isa, addr, kind, nondet),
            Self::Win32(arc) => arc
                .lock()
                .map_err(|_p| EmuExit::HostTrap("win32 env lock poisoned".to_owned()))?
                .handle_syscall(cpu, mmu, isa, addr, kind, nondet),
            Self::Darwin(arc) => arc
                .lock()
                .map_err(|_p| EmuExit::HostTrap("darwin env lock poisoned".to_owned()))?
                .handle_syscall(cpu, mmu, isa, addr, kind, nondet),
        }
    }

    pub(crate) fn stdio_and_traces(&self) -> Result<UserStdioAndTraces, FfiError> {
        match self {
            Self::Linux(arc) => {
                let g = arc
                    .lock()
                    .map_err(|_p| FfiError::panic_error("linux env lock poisoned"))?;
                Ok(UserStdioAndTraces {
                    stdout: g.stdout().to_vec(),
                    stderr: g.stderr().to_vec(),
                    mock_net_events: g.mock_net_events().to_vec(),
                    syscalls: g.syscall_trace().to_vec(),
                })
            }
            Self::Win32(arc) => {
                let g = arc
                    .lock()
                    .map_err(|_p| FfiError::panic_error("win32 env lock poisoned"))?;
                Ok(UserStdioAndTraces {
                    stdout: g.stdout().to_vec(),
                    stderr: g.stderr().to_vec(),
                    mock_net_events: Vec::new(),
                    syscalls: Vec::new(),
                })
            }
            Self::Darwin(arc) => {
                let g = arc
                    .lock()
                    .map_err(|_p| FfiError::panic_error("darwin env lock poisoned"))?;
                Ok(UserStdioAndTraces {
                    stdout: g.stdout().to_vec(),
                    stderr: g.stderr().to_vec(),
                    mock_net_events: Vec::new(),
                    syscalls: Vec::new(),
                })
            }
        }
    }
}

/// Syscall router supporting a deferred C hook plus optional user-mode OS env fallback.
struct FfiSyscallRouter {
    user_env: Option<FfiUserEnv>,
    has_hook: Arc<AtomicBool>,
    bypass_once: Arc<AtomicBool>,
    pending: Arc<Mutex<Option<PendingSyscall>>>,
}

impl SyscallHandler for FfiSyscallRouter {
    fn handle_syscall(
        &mut self,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        addr: Address,
        kind: SyscallKind,
        nondet: Option<&mut dyn NondetSource>,
    ) -> Result<Option<i32>, EmuExit> {
        let bypass = self.bypass_once.swap(false, Ordering::AcqRel);
        if self.has_hook.load(Ordering::Acquire) && !bypass {
            let mut info = encode_syscall_kind(kind);
            info.addr = addr.offset;
            let mut slot = self
                .pending
                .lock()
                .map_err(|_p| EmuExit::HostTrap("syscall pending lock poisoned".to_owned()))?;
            *slot = Some(info);
            return Err(EmuExit::HostTrap(SYSCALL_DEFER_TAG.to_owned()));
        }
        if let Some(ref env) = self.user_env {
            env.handle_syscall(cpu, mmu, isa, addr, kind, nondet)
        } else {
            Err(EmuExit::HostTrap(format!(
                "unhandled syscall {kind:?} at {:#x}",
                addr.offset
            )))
        }
    }
}

/// Outcome returned by a C `CALLOTHER` user-op callback.
#[derive(Clone, Copy, Debug)]
pub(crate) struct UserOpHookResult {
    /// Callback return code (`0` = handled, `1` = delegate, other = abort).
    pub(crate) rc: i32,
    /// Optional return value written when `rc == 0` and `out_size > 0`.
    pub(crate) value: u64,
}

/// Safe trait implemented by `emu_api.rs` to invoke a C `CALLOTHER` userop callback.
pub(crate) trait RawUserOpInvoker: Send + Sync {
    /// Invoke the C callback and return its [`UserOpHookResult`].
    fn invoke(&self, addr: u64, name: &str, args: &[u64], out_size: u8) -> UserOpHookResult;
}

/// Outcome returned by [`RawUserOpInvoker`] wrapper.
struct FfiUserOpRouter {
    default: DefaultUserOpHandler,
    hook: Arc<Mutex<Option<Box<dyn RawUserOpInvoker>>>>,
}

impl UserOpHandler for FfiUserOpRouter {
    fn handle(
        &mut self,
        user_op: UserOpId,
        name: &str,
        args: &[Value],
        out_size: Option<u8>,
        ctx: &mut UserOpContext<'_>,
    ) -> Result<UserOpOutcome, EmuExit> {
        let hook_guard = self
            .hook
            .lock()
            .map_err(|_p| EmuExit::HostTrap("userop hook lock poisoned".to_owned()))?;
        if let Some(ref invoker) = *hook_guard {
            let raw_args: Vec<u64> = args.iter().map(Value::as_u64).collect();
            let width = out_size.unwrap_or(0);
            let res = invoker.invoke(ctx.addr.offset, name, &raw_args, width);
            if res.rc == 0 {
                if let Some(sz) = out_size {
                    let valid = validate_width(usize::from(sz))
                        .map_err(|err| EmuExit::HostTrap(format!("invalid userop width: {err}")))?;
                    let v = Value::from_u64(res.value, valid);
                    return Ok(UserOpOutcome::Continue(Some(v)));
                }
                return Ok(UserOpOutcome::Continue(None));
            }
            if res.rc != 1 {
                return Err(EmuExit::HostTrap(format!(
                    "userop hook `{name}` aborted with rc={}",
                    res.rc
                )));
            }
        }
        drop(hook_guard);
        self.default.handle(user_op, name, args, out_size, ctx)
    }
}

/// ISA-tagged emulator snapshot rejecting cross-ISA restores.
pub(crate) struct TaggedEmuSnapshot {
    spec_digest: [u8; 32],
    language_id: String,
    snap: EmuSnapshot,
}

/// Execution summary of a single FFI `step` or `run` chunk (returned while mutex is held).
pub(crate) struct StepChunk {
    /// Emulation exit reason.
    pub(crate) exit: EmuExit,
    /// Deferred syscall awaiting unlocked dispatch, if any.
    pub(crate) deferred_syscall: Option<PendingSyscall>,
    /// Memory events observed during the step (when mem hook is active).
    pub(crate) mem_events: Vec<MemHookEvent>,
    /// Tier descriptor string.
    pub(crate) tier: &'static str,
    /// Number of instructions retired in this chunk.
    pub(crate) retired: u64,
}

/// Opaque standalone emulator stored behind a [`crate::HandleKind::Emulator`] handle.
pub(crate) struct FfiEmulator {
    pub(crate) emu: Emulator,
    jit: Option<JitEngine>,
    pub(crate) use_jit: bool,
    pub(crate) sandbox: SandboxMode,
    pub(crate) safe_cfg: FfiSafeModeState,
    pub(crate) user_env: Option<FfiUserEnv>,
    pub(crate) last_exit_code: Option<i32>,
    dirty_base: Option<EmuSnapshot>,
    pub(crate) mem_hook_enabled: Arc<AtomicBool>,
    pub(crate) mem_events: Arc<Mutex<Vec<MemHookEvent>>>,
    syscall_hook_enabled: Arc<AtomicBool>,
    syscall_bypass_once: Arc<AtomicBool>,
    syscall_pending: Arc<Mutex<Option<PendingSyscall>>>,
    userop_hook: Arc<Mutex<Option<Box<dyn RawUserOpInvoker>>>>,
    code_hook_installed: bool,
}

impl FfiEmulator {
    /// Wrap a compiled ISA in a fresh standalone emulator.
    pub(crate) fn new(isa: Arc<CompiledIsa>) -> Self {
        let mut emu = Emulator::from_compiled_isa(isa);
        let mem_hook_enabled = Arc::new(AtomicBool::new(false));
        let mem_events = Arc::new(Mutex::new(Vec::new()));
        let syscall_hook_enabled = Arc::new(AtomicBool::new(false));
        let syscall_bypass_once = Arc::new(AtomicBool::new(false));
        let syscall_pending = Arc::new(Mutex::new(None));
        let userop_hook: Arc<Mutex<Option<Box<dyn RawUserOpInvoker>>>> = Arc::new(Mutex::new(None));
        emu.set_code_injector(Some(Box::new(FfiMemCapture {
            enabled: Arc::clone(&mem_hook_enabled),
            events: Arc::clone(&mem_events),
            #[cfg(feature = "lua")]
            lua: None,
        })));
        emu.set_syscall_handler(Some(Box::new(FfiSyscallRouter {
            user_env: None,
            has_hook: Arc::clone(&syscall_hook_enabled),
            bypass_once: Arc::clone(&syscall_bypass_once),
            pending: Arc::clone(&syscall_pending),
        })));
        emu.set_user_op_handler(Box::new(FfiUserOpRouter {
            default: DefaultUserOpHandler,
            hook: Arc::clone(&userop_hook),
        }));
        let sandbox = global_sandbox_mode();
        Self {
            emu,
            jit: None,
            use_jit: false,
            sandbox,
            safe_cfg: FfiSafeModeState::for_sandbox(sandbox),
            user_env: None,
            last_exit_code: None,
            dirty_base: None,
            mem_hook_enabled,
            mem_events,
            syscall_hook_enabled,
            syscall_bypass_once,
            syscall_pending,
            userop_hook,
            code_hook_installed: false,
        }
    }

    pub(crate) fn default_space(&self) -> gndli_core::AddressSpaceId {
        self.emu.isa_info().default_space
    }

    fn ensure_jit(&mut self) -> Result<(), FfiError> {
        check_jit_allowed(self.sandbox)?;
        if self.jit.is_some() {
            return Ok(());
        }
        let is_x64 = matches!(self.emu.isa_info().arch, ArchId::X86_64);
        let cfg = JitConfig {
            enable_t1: is_x64,
            enable_t2: true,
            enable_chaining: true,
            policy: TierPolicy::Deterministic {
                t1_threshold: if is_x64 { 8 } else { u64::MAX },
                t2_threshold: if is_x64 { 64 } else { 16 },
            },
            ..JitConfig::default()
        };
        let mut eng = JitEngine::new(cfg)
            .map_err(|err| FfiError::runtime_error(format!("init JIT engine: {err}")))?;
        if self.has_userop_hook() {
            eng.set_intercept_mask(INTERCEPT_CALLOTHER);
            let _epoch = eng.bump_callother_epoch();
        }
        self.jit = Some(eng);
        Ok(())
    }

    fn flush_jit_tlb(&mut self) -> Result<(), FfiError> {
        if let Some(ref mut jit) = self.jit {
            let _flushed = jit
                .flush_data_tlbs(&self.emu)
                .map_err(|err| FfiError::runtime_error(format!("flush JIT TLB: {err}")))?;
        }
        Ok(())
    }

    fn flush_jit_and_decode(&mut self) -> Result<(), FfiError> {
        self.emu.clear_decode_cache();
        if let Some(ref mut jit) = self.jit {
            let _flushed = jit
                .flush()
                .map_err(|err| FfiError::runtime_error(format!("flush JIT cache: {err}")))?;
        }
        Ok(())
    }

    pub(crate) fn set_jit(&mut self, enable: bool) -> Result<(), FfiError> {
        if enable {
            check_jit_allowed(self.sandbox)?;
            self.ensure_jit()?;
        }
        self.use_jit = enable;
        Ok(())
    }

    pub(crate) fn mem_map(&mut self, addr: u64, size: u64, perms: u32) -> Result<(), FfiError> {
        validate_mem_range(addr, size)?;
        let pp = decode_page_perms(perms)?;
        check_total_mapped_pages(self.emu.mmu().mapped_page_count(), addr, size)?;
        let sp = self.default_space();
        self.emu
            .mmu_mut()
            .map_range(Address::new(sp, addr), size, pp)
            .map_err(|err| FfiError::runtime_error(format!("mem_map: {err}")))?;
        self.flush_jit_tlb()
    }

    pub(crate) fn mem_unmap(&mut self, addr: u64, size: u64) -> Result<(), FfiError> {
        validate_mem_range(addr, size)?;
        let sp = self.default_space();
        self.emu
            .mmu_mut()
            .unmap_range(Address::new(sp, addr), size)
            .map_err(|err| FfiError::runtime_error(format!("mem_unmap: {err}")))?;
        self.flush_jit_and_decode()
    }

    pub(crate) fn mem_protect(&mut self, addr: u64, size: u64, perms: u32) -> Result<(), FfiError> {
        validate_mem_range(addr, size)?;
        let pp = decode_page_perms(perms)?;
        let sp = self.default_space();
        self.emu
            .mmu_mut()
            .protect_range(Address::new(sp, addr), size, pp)
            .map_err(|err| FfiError::runtime_error(format!("mem_protect: {err}")))?;
        self.flush_jit_and_decode()
    }

    pub(crate) fn mem_read(&mut self, addr: u64, len: usize) -> Result<Vec<u8>, FfiError> {
        let mut buf = vec![0u8; len];
        if len > 0 {
            let sp = self.default_space();
            self.emu
                .mmu_mut()
                .read_bytes(Address::new(sp, addr), &mut buf)
                .map_err(|err| FfiError::runtime_error(format!("mem_read: {err}")))?;
        }
        Ok(buf)
    }

    pub(crate) fn mem_write(&mut self, addr: u64, data: &[u8]) -> Result<(), FfiError> {
        if !data.is_empty() {
            let sp = self.default_space();
            self.emu
                .mmu_mut()
                .write_bytes(Address::new(sp, addr), data)
                .map_err(|err| FfiError::runtime_error(format!("mem_write: {err}")))?;
            if self.emu.mmu().has_smc_events() {
                let _events = self.emu.drain_smc_events();
                self.flush_jit_and_decode()?;
            }
        }
        Ok(())
    }

    pub(crate) fn reg_read(&self, name: &str) -> Result<u128, FfiError> {
        self.emu
            .get_reg(name)
            .map_err(|err| FfiError::not_found(format!("reg_read `{name}`: {err}")))
    }

    pub(crate) fn reg_write(&mut self, name: &str, val: u128) -> Result<(), FfiError> {
        self.emu
            .set_reg(name, val)
            .map_err(|err| FfiError::not_found(format!("reg_write `{name}`: {err}")))
    }

    pub(crate) fn get_pc(&self) -> u64 {
        self.emu.pc().offset
    }

    pub(crate) fn set_pc(&mut self, pc: u64) {
        let sp = self.default_space();
        self.emu.cpu_mut().halted = false;
        self.emu.set_pc(Address::new(sp, pc));
    }

    pub(crate) fn icount(&self) -> u64 {
        self.emu.icount()
    }

    pub(crate) fn state_digest(&self) -> [u8; 32] {
        self.emu.state_digest()
    }

    pub(crate) fn bp_add(&mut self, addr: u64) {
        let sp = self.default_space();
        self.emu.add_breakpoint(Address::new(sp, addr));
    }

    pub(crate) fn bp_remove(&mut self, addr: u64) -> bool {
        let sp = self.default_space();
        self.emu.remove_breakpoint(Address::new(sp, addr))
    }

    pub(crate) fn snapshot(&mut self) -> TaggedEmuSnapshot {
        TaggedEmuSnapshot {
            spec_digest: self.emu.spec_digest(),
            language_id: self.emu.isa_info().language_id.clone(),
            snap: self.emu.snapshot(),
        }
    }

    pub(crate) fn restore(&mut self, tagged: &TaggedEmuSnapshot) -> Result<(), FfiError> {
        if tagged.spec_digest != self.emu.spec_digest()
            || tagged.language_id != self.emu.isa_info().language_id
        {
            return Err(FfiError::invalid_arg(format!(
                "snapshot ISA `{}` does not match emulator ISA `{}`",
                tagged.language_id,
                self.emu.isa_info().language_id
            )));
        }
        self.emu.restore(&tagged.snap);
        self.dirty_base = None;
        let _events = self.emu.drain_smc_events();
        self.flush_jit_and_decode()
    }

    pub(crate) fn begin_dirty_log(&mut self) {
        self.dirty_base = Some(self.emu.snapshot());
        self.emu.mmu_mut().begin_dirty_log();
    }

    pub(crate) fn stop_dirty_log(&mut self) {
        self.emu.mmu_mut().stop_dirty_log();
        self.dirty_base = None;
    }

    pub(crate) fn restore_dirty(&mut self, keep_active: bool) -> Result<usize, FfiError> {
        let report = if let Some(ref base) = self.dirty_base {
            self.emu.restore_dirty_from(base, keep_active)
        } else {
            self.emu.mmu_mut().restore_dirty_report(keep_active)
        };
        if !keep_active {
            self.dirty_base = None;
        }
        if report.touched_code_page {
            let _events = self.emu.drain_smc_events();
            self.flush_jit_and_decode()?;
        } else {
            self.flush_jit_tlb()?;
        }
        Ok(report.pages_restored)
    }

    pub(crate) fn set_code_hook_installed(&mut self, installed: bool) {
        self.code_hook_installed = installed;
    }

    pub(crate) fn set_mem_hook_enabled(&mut self, enabled: bool) {
        self.mem_hook_enabled.store(enabled, Ordering::Release);
    }

    pub(crate) fn set_syscall_hook_enabled(&mut self, enabled: bool) {
        self.syscall_hook_enabled.store(enabled, Ordering::Release);
    }

    fn has_userop_hook(&self) -> bool {
        match self.userop_hook.lock() {
            Ok(g) => g.is_some(),
            Err(poisoned) => poisoned.into_inner().is_some(),
        }
    }

    pub(crate) fn set_userop_hook(
        &mut self,
        hook: Option<Box<dyn RawUserOpInvoker>>,
    ) -> Result<(), FfiError> {
        let active = hook.is_some();
        let mut guard = self
            .userop_hook
            .lock()
            .map_err(|_p| FfiError::panic_error("userop hook lock poisoned"))?;
        *guard = hook;
        drop(guard);
        if let Some(ref mut jit) = self.jit {
            jit.set_intercept_mask(if active { INTERCEPT_CALLOTHER } else { 0 });
            let _epoch = jit.bump_callother_epoch();
        }
        Ok(())
    }

    pub(crate) fn needs_single_step(&self) -> bool {
        self.code_hook_installed || self.mem_hook_enabled.load(Ordering::Acquire)
    }

    pub(crate) fn has_code_hook(&self) -> bool {
        self.code_hook_installed
    }

    pub(crate) fn step_budget_for(&self, max_insns: u64) -> u64 {
        match self.safe_cfg.limits.effective_step_budget() {
            Some(cap) => max_insns.min(cap),
            None => max_insns,
        }
    }

    pub(crate) fn timeout_ms(&self) -> Option<u64> {
        self.safe_cfg.limits.timeout_ms
    }

    pub(crate) fn decode_insn_len(&mut self, pc: u64) -> u32 {
        let sp = self.default_space();
        let ctx = self.emu.context();
        match self.emu.decode_at(Address::new(sp, pc), ctx) {
            Ok(inst) => u32::from(inst.len),
            Err(_fault) => 0,
        }
    }

    /// Execute one chunk (1 instruction when hooks are installed, or up to `budget` otherwise).
    pub(crate) fn run_chunk(
        &mut self,
        budget: u64,
        remaining_timeout_ms: Option<u64>,
    ) -> Result<StepChunk, FfiError> {
        if self.use_jit {
            check_jit_allowed(self.sandbox)?;
        }
        if let Ok(mut slot) = self.syscall_pending.lock() {
            *slot = None;
        }
        if let Ok(mut evs) = self.mem_events.lock() {
            evs.clear();
        }
        let before = self.emu.icount();
        let hooked = self.needs_single_step();
        let eff_budget = match self.safe_cfg.limits.effective_step_budget() {
            Some(cap) => budget.min(cap),
            None => budget,
        };
        #[cfg(feature = "lua")]
        let lua_res = self.run_lua_hooks_chunk(eff_budget, remaining_timeout_ms)?;
        #[cfg(not(feature = "lua"))]
        let lua_res: Option<EmuExit> = None;

        let (exit, tier) = if let Some(ex) = lua_res {
            (ex, "tier0_lua")
        } else if hooked || eff_budget == 1 {
            let ex = self.emu.step_insn();
            (ex, if hooked { "tier0_hooked" } else { "tier0" })
        } else if remaining_timeout_ms.is_some()
            || self.safe_cfg.limits.timeout_ms.is_some()
            || self.safe_cfg.safe_mode
            || self.safe_cfg.limits.max_steps.is_some()
        {
            let mut lim = self.safe_cfg.limits;
            lim.max_steps = Some(eff_budget);
            if let Some(rem_ms) = remaining_timeout_ms {
                lim.timeout_ms = Some(rem_ms);
            }
            let ex = run_emulator_with_limits(&mut self.emu, &lim, None);
            (ex, "tier0_bounded")
        } else if self.use_jit {
            check_jit_allowed(self.sandbox)?;
            self.ensure_jit()?;
            let jit = self
                .jit
                .as_mut()
                .ok_or_else(|| FfiError::runtime_error("JIT engine missing"))?;
            let ex = jit
                .run(&mut self.emu, eff_budget)
                .map_err(|err| FfiError::runtime_error(format!("JIT run: {err}")))?;
            (ex, "jit")
        } else {
            let ex = self.emu.run(eff_budget);
            (ex, "tier0")
        };
        let retired = self.emu.icount().saturating_sub(before);
        let deferred_syscall = match &exit {
            EmuExit::HostTrap(msg) if msg == SYSCALL_DEFER_TAG => self
                .syscall_pending
                .lock()
                .map_err(|_p| FfiError::panic_error("syscall pending lock poisoned"))?
                .take(),
            _ => None,
        };
        if let EmuExit::SyscallExit(code) = exit {
            self.last_exit_code = Some(code);
        }
        let mem_events = if self.mem_hook_enabled.load(Ordering::Acquire) {
            self.mem_events
                .lock()
                .map_err(|_p| FfiError::panic_error("mem events lock poisoned"))?
                .drain(..)
                .collect()
        } else {
            Vec::new()
        };
        Ok(StepChunk {
            exit,
            deferred_syscall,
            mem_events,
            tier,
            retired,
        })
    }

    /// Advance past a syscall instruction after an unlocked syscall hook returned `0` (handled),
    /// unless the callback explicitly redirected `PC`.
    pub(crate) fn complete_handled_syscall(&mut self, syscall_addr: u64) {
        if self.get_pc() == syscall_addr {
            let len = u64::from(self.decode_insn_len(syscall_addr));
            if len > 0 {
                self.set_pc(syscall_addr.wrapping_add(len));
            }
        }
        self.emu.add_icount(1);
    }

    /// Mark the next syscall invocation to bypass the hook and delegate to [`LinuxUserEnv`].
    pub(crate) fn set_syscall_bypass_once(&mut self) {
        self.syscall_bypass_once.store(true, Ordering::Release);
    }

    pub(crate) fn record_exit_code(&mut self, code: i32) {
        self.last_exit_code = Some(code);
    }

    pub(crate) fn jit_stats_json(&self) -> Result<String, FfiError> {
        match self.jit.as_ref() {
            Some(jit) => {
                let s = jit.stats();
                encode_dto(&FfiJitStatsInitialized {
                    enabled: self.use_jit,
                    tier0_insns: s.tier0_insns,
                    tier1_entries: s.tier1_entries,
                    tier1_insns: s.tier1_insns,
                    tier2_entries: s.tier2_entries,
                    tier2_insns: s.tier2_insns,
                    tier1_compiles: s.tier1_compiles,
                    tier2_compiles: s.tier2_compiles,
                    cache_hits: s.cache_hits,
                    cache_misses: s.cache_misses,
                    chain_links: s.chain_links,
                    promotions: s.promotions,
                    bailouts: s.bailouts,
                    smc_invalidations: s.smc_invalidations,
                    flushes: s.flushes,
                    active_slots: s.active_slots,
                    host_simd_tier: s.host_simd_tier,
                })
            }
            None => encode_dto(&FfiJitStatsUninitialized {
                enabled: self.use_jit,
                initialized: false,
            }),
        }
    }

    pub(crate) fn set_sanitizers_json(&mut self, opts_json: &str) -> Result<(), FfiError> {
        let parsed: FfiSanitizerOptions = parse_req_dto(opts_json, "opts_json")?;
        let mut cfg = *self.emu.config();
        let mut san: SanitizerConfig = cfg.sanitizers;
        if let Some(v) = parsed.msan_uninit {
            san.msan_uninit = v;
        }
        if let Some(v) = parsed.asan_heap {
            san.asan_heap = v;
        }
        if let Some(v) = parsed.shadow_call_stack {
            san.shadow_call_stack = v;
        }
        if let Some(v) = parsed.shadow_stack_max_depth {
            san.shadow_stack_max_depth = usize::try_from(v)
                .map_err(|_ov| FfiError::invalid_arg("shadow_stack_max_depth exceeds usize"))?;
        }
        if let Some(v) = parsed.asan_redzone {
            san.asan_redzone = v;
        }
        if let Some(v) = parsed.asan_quarantine_limit {
            san.asan_quarantine_limit = usize::try_from(v)
                .map_err(|_ov| FfiError::invalid_arg("asan_quarantine_limit exceeds usize"))?;
        }
        cfg.sanitizers = san;
        self.emu.set_config(cfg);
        Ok(())
    }

    pub(crate) fn set_taint_mode(&mut self, mode: u32) -> Result<(), FfiError> {
        let tag_mode = match mode {
            0 => ShadowTagMode::Off,
            1 => ShadowTagMode::BitExact,
            2 => ShadowTagMode::LabelU32,
            3 => ShadowTagMode::ConcolicSymId,
            other => {
                return Err(FfiError::invalid_arg(format!(
                    "invalid taint mode {other} (expected 0..=3)"
                )));
            }
        };
        self.emu.set_shadow_mode(tag_mode);
        Ok(())
    }

    pub(crate) fn taint_mem(&mut self, addr: u64, len: usize, tag: u32) {
        if len > 0 {
            self.emu.shadow().set_mem_range(addr, len, tag);
        }
    }

    pub(crate) fn get_mem_taint(&mut self, addr: u64, len: usize) -> u32 {
        if len == 0 {
            0
        } else {
            self.emu.shadow_mut().get_mem_range(addr, len)
        }
    }

    pub(crate) fn taint_reg(&mut self, name: &str, tag: u32) -> Result<(), FfiError> {
        let vn = self
            .emu
            .isa_info()
            .registers
            .varnode_by_name(name)
            .ok_or_else(|| FfiError::not_found(format!("unknown register `{name}`")))?;
        self.emu
            .shadow_mut()
            .set_reg_range(vn.offset as usize, vn.size as usize, tag);
        Ok(())
    }

    pub(crate) fn get_reg_taint(&mut self, name: &str) -> Result<u32, FfiError> {
        let vn = self
            .emu
            .isa_info()
            .registers
            .varnode_by_name(name)
            .ok_or_else(|| FfiError::not_found(format!("unknown register `{name}`")))?;
        Ok(self
            .emu
            .shadow_mut()
            .get_reg_range(vn.offset as usize, vn.size as usize))
    }

    pub(crate) fn attach_user_env(&mut self, env: FfiUserEnv) -> Result<(), FfiError> {
        self.user_env = Some(env.clone());
        self.last_exit_code = None;
        self.emu
            .set_syscall_handler(Some(Box::new(FfiSyscallRouter {
                user_env: Some(env),
                has_hook: Arc::clone(&self.syscall_hook_enabled),
                bypass_once: Arc::clone(&self.syscall_bypass_once),
                pending: Arc::clone(&self.syscall_pending),
            })));
        let _events = self.emu.drain_smc_events();
        self.flush_jit_and_decode()
    }
}

#[cfg(test)]
mod dirty_restore_tests {
    use std::sync::Arc;

    use gndli_agent::gndli_emu::AsanLite;
    use gndli_agent::gndli_sleigh::{CompiledIsa, LanguageRegistry};
    use gndli_core::{Address, ShadowTagMode};

    use super::FfiEmulator;

    fn load_x64_isa() -> Option<Arc<CompiledIsa>> {
        let dir = std::env::var_os("GONDELI_GHIDRA_SLA_DIR")
            .or_else(|| std::env::var_os("GONDELI_SLEIGH_DIR"))?;
        let mut reg = LanguageRegistry::new();
        let count = reg
            .scan_processors_dir(std::path::Path::new(&dir))
            .expect("scan processors dir");
        if count == 0 {
            return None;
        }
        Some(Arc::new(
            reg.load_language("x86:LE:64:default", None)
                .expect("load x86_64 isa"),
        ))
    }

    #[test]
    fn ffi_emu_restore_dirty_resets_asan_cursor_and_taint() {
        let Some(isa) = load_x64_isa() else {
            return;
        };
        let mut ffi = FfiEmulator::new(isa);
        let space = ffi.default_space();
        ffi.emu
            .set_asan(Some(AsanLite::new(space, 0x7000_0000, 0x1000, 16, 4)));
        ffi.emu.set_shadow_mode(ShadowTagMode::BitExact);
        ffi.begin_dirty_log();
        let mut first_ptr = None;
        for iter in 0..16usize {
            let mut mmu = std::mem::take(ffi.emu.mmu_mut());
            let asan = ffi.emu.asan_mut().expect("asan");
            let ptr = asan.alloc(&mut mmu, 1024, 16).expect("alloc");
            asan.free(&mut mmu, ptr, Address::new(space, 0x1000))
                .expect("free");
            *ffi.emu.mmu_mut() = mmu;
            match first_ptr {
                None => first_ptr = Some(ptr),
                Some(exp) => assert_eq!(ptr, exp, "iter {iter}: ASan cursor drifted"),
            }
            ffi.emu.shadow().set_mem_range(0x2000, 4, 0xff);
            let _pages = ffi.restore_dirty(iter < 15).expect("restore_dirty");
            let asan_after = ffi.emu.asan_mut().expect("asan");
            assert_eq!(asan_after.live_count(), 0);
            assert_eq!(asan_after.quarantine_count(), 0);
            assert_eq!(ffi.emu.shadow_mut().get_mem_range(0x2000, 4), 0);
        }
    }
}

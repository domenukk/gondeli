// SPDX-License-Identifier: MIT OR Apache-2.0
//! Passive `CodeInjector` and `SyscallHandler` adapters split from `hooks.rs`.

use core::fmt;
use std::sync::{Arc, Mutex};

use cit_lua::{LuaMultiValue, LuaValue};
use gndli_core::Address;
use gndli_emu::{
    CodeInjector, CpuState, EmuExit, NondetSource, SoftMmu, SyscallHandler, SyscallKind,
};
use gndli_sleigh::{DecodedInst, IsaInfo};

use crate::bridge::SnapshotStore;
use crate::hooks::CONTINUE_SENTINEL;
use crate::runtime::{EmuCallRequest, HandlerSlot, LuaConfig, LuaEngine, LuaError, u64_to_lua_int};
use crate::runtime_sandbox::{DecodedSyscallSentinel, decode_action_table, decode_syscall_table};
use crate::userop::{HALT_SENTINEL, UNHANDLED_SENTINEL};

const SYSCALL_SLOT_PREFIX: &str = "syscall";

/// Cloneable handle to a [`LuaCodeInjector`]'s captured callback error slot.
///
/// Clone or obtain via [`LuaCodeInjector::error_slot`] before moving the injector into
/// `Box<dyn CodeInjector>` so callers can still inspect or drain the last [`LuaError`] after
/// execution completes.
#[derive(Clone, Debug)]
pub struct LuaErrorSlot {
    inner: Arc<Mutex<Option<LuaError>>>,
}

impl LuaErrorSlot {
    /// Take and clear the most recent captured Lua callback error, if any.
    pub fn take_last_error(&self) -> Result<Option<LuaError>, LuaError> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|err| LuaError::Poisoned(err.to_string()))?;
        Ok(guard.take())
    }

    /// Return a clone of the most recent captured Lua callback error without clearing it.
    pub fn last_error(&self) -> Result<Option<LuaError>, LuaError> {
        let guard = self
            .inner
            .lock()
            .map_err(|err| LuaError::Poisoned(err.to_string()))?;
        Ok(guard.clone())
    }

    /// Return `true` if an unconsumed Lua callback error is currently recorded.
    pub fn has_error(&self) -> Result<bool, LuaError> {
        let guard = self
            .inner
            .lock()
            .map_err(|err| LuaError::Poisoned(err.to_string()))?;
        Ok(guard.is_some())
    }
}

/// Passive [`CodeInjector`] adapter forwarding instruction, edge, memory, and fault events to a
/// [`LuaEngine`].
///
/// Define optional global functions:
/// - `on_insn(addr, mnemonic, len, icount)`
/// - `on_edge(from, to, is_indirect)`
/// - `on_mem_read(addr, size)`
/// - `on_mem_write(addr, size)`
/// - `on_fault(pc, addr, size, is_write)`
///
/// Any callback may return `false` or `gndli.Action.Stop` to request an immediate stop via
/// [`CodeInjector::take_pending_trap`]. Any Lua runtime error is retrievable via
/// [`Self::take_last_error`] (or through a cloned [`LuaErrorSlot`] obtained from
/// [`Self::error_slot`] prior to boxing); resource exhaustion errors (`FuelExhausted` /
/// `MemoryExhausted`) and (when `trap_on_error` is enabled) all runtime errors also raise an
/// immediate pending trap so runaway hooks never spin.
#[derive(Clone)]
pub struct LuaCodeInjector {
    engine: Arc<LuaEngine>,
    has_on_insn: bool,
    has_on_edge: bool,
    has_on_mem_read: bool,
    has_on_mem_write: bool,
    has_on_fault: bool,
    trap_on_error: bool,
    last_error: Arc<Mutex<Option<LuaError>>>,
    pending_trap: Arc<Mutex<Option<EmuExit>>>,
}

impl fmt::Debug for LuaCodeInjector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LuaCodeInjector")
            .field("engine", &self.engine)
            .field("has_on_insn", &self.has_on_insn)
            .field("has_on_edge", &self.has_on_edge)
            .field("has_on_mem_read", &self.has_on_mem_read)
            .field("has_on_mem_write", &self.has_on_mem_write)
            .field("has_on_fault", &self.has_on_fault)
            .finish()
    }
}

impl LuaCodeInjector {
    /// Construct a [`LuaCodeInjector`] from Lua source defining any supported passive hook globals.
    pub fn from_source(source: &str, config: LuaConfig) -> Result<Self, LuaError> {
        let engine = Arc::new(LuaEngine::new(config)?);
        engine.exec(source)?;
        Self::from_engine(engine)
    }

    /// Wrap an existing [`LuaEngine`] that already defines passive hook globals.
    pub fn from_engine(engine: Arc<LuaEngine>) -> Result<Self, LuaError> {
        let has_on_insn = engine.has_function("on_insn")?;
        let has_on_edge = engine.has_function("on_edge")?;
        let has_on_mem_read = engine.has_function("on_mem_read")?;
        let has_on_mem_write = engine.has_function("on_mem_write")?;
        let has_on_fault = engine.has_function("on_fault")?;
        Ok(Self {
            engine,
            has_on_insn,
            has_on_edge,
            has_on_mem_read,
            has_on_mem_write,
            has_on_fault,
            trap_on_error: false,
            last_error: Arc::new(Mutex::new(None)),
            pending_trap: Arc::new(Mutex::new(None)),
        })
    }

    /// Configure whether every Lua callback error triggers an immediate [`EmuExit::HostTrap`].
    #[must_use]
    pub const fn with_trap_on_error(mut self, enabled: bool) -> Self {
        self.trap_on_error = enabled;
        self
    }

    /// Borrow the underlying shared [`LuaEngine`].
    #[must_use]
    pub const fn engine(&self) -> &Arc<LuaEngine> {
        &self.engine
    }

    /// Return `true` when `on_insn` is registered on the backing engine.
    #[must_use]
    pub const fn has_on_insn(&self) -> bool {
        self.has_on_insn
    }

    /// Return `true` when `on_edge` is registered on the backing engine.
    #[must_use]
    pub const fn has_on_edge(&self) -> bool {
        self.has_on_edge
    }

    /// Return `true` when `on_mem_read` is registered on the backing engine.
    #[must_use]
    pub const fn has_on_mem_read(&self) -> bool {
        self.has_on_mem_read
    }

    /// Return `true` when `on_mem_write` is registered on the backing engine.
    #[must_use]
    pub const fn has_on_mem_write(&self) -> bool {
        self.has_on_mem_write
    }

    /// Return `true` when `on_fault` is registered on the backing engine.
    #[must_use]
    pub const fn has_on_fault(&self) -> bool {
        self.has_on_fault
    }

    /// Return `true` when at least one passive Lua hook callback is defined.
    #[must_use]
    pub const fn has_any(&self) -> bool {
        self.has_on_insn
            || self.has_on_edge
            || self.has_on_mem_read
            || self.has_on_mem_write
            || self.has_on_fault
    }

    /// Return a cloneable [`LuaErrorSlot`] pointing at this injector's captured error slot.
    #[must_use]
    pub fn error_slot(&self) -> LuaErrorSlot {
        LuaErrorSlot {
            inner: Arc::clone(&self.last_error),
        }
    }

    /// Return a clone of the most recent captured Lua callback error without clearing it.
    pub fn last_error(&self) -> Result<Option<LuaError>, LuaError> {
        self.error_slot().last_error()
    }

    /// Take the most recent captured Lua callback error, if any.
    pub fn take_last_error(&self) -> Result<Option<LuaError>, LuaError> {
        self.error_slot().take_last_error()
    }

    fn set_pending_trap(&self, exit: EmuExit) {
        let mut guard = match self.pending_trap.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if guard.is_none() {
            *guard = Some(exit);
        }
    }

    fn handle_callback_result(&self, name: &str, res: Result<LuaValue, LuaError>) {
        match res {
            Ok(val) => {
                let wants_stop = match &val {
                    LuaValue::Bool(false) => true,
                    LuaValue::Bytes(b) if b.as_slice() == b"stop" => true,
                    other => matches!(
                        decode_action_table(other),
                        Some(Ok(crate::hooks::HookAction::Stop))
                    ),
                };
                if wants_stop {
                    self.set_pending_trap(EmuExit::HostTrap(format!("stopped by Lua {name} hook")));
                }
            }
            Err(err) => {
                let must_trap = self.trap_on_error
                    || matches!(
                        err,
                        LuaError::FuelExhausted { .. } | LuaError::MemoryExhausted(_)
                    );
                if must_trap {
                    self.set_pending_trap(EmuExit::HostTrap(format!("Lua {name} hook: {err}")));
                }
                self.record_err(err);
            }
        }
    }

    fn record_err(&self, err: LuaError) {
        let mut guard = match self.last_error.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = Some(err);
    }
}

impl CodeInjector for LuaCodeInjector {
    fn is_active(&self) -> bool {
        self.has_any()
    }

    fn on_insn_start(&mut self, addr: Address, decoded: &DecodedInst, cpu: &CpuState) {
        if !self.has_on_insn {
            return;
        }
        let args = LuaMultiValue(vec![
            LuaValue::Int(u64_to_lua_int(addr.offset)),
            LuaValue::Bytes(decoded.mnemonic.as_bytes().to_vec()),
            LuaValue::Int(i64::from(decoded.len)),
            LuaValue::Int(u64_to_lua_int(cpu.icount)),
        ]);
        let res = self.engine.call("on_insn", args);
        self.handle_callback_result("on_insn", res);
    }

    fn on_edge(&mut self, from: Address, to: Address, is_indirect: bool) {
        if !self.has_on_edge {
            return;
        }
        let args = LuaMultiValue(vec![
            LuaValue::Int(u64_to_lua_int(from.offset)),
            LuaValue::Int(u64_to_lua_int(to.offset)),
            LuaValue::Bool(is_indirect),
        ]);
        let res = self.engine.call("on_edge", args);
        self.handle_callback_result("on_edge", res);
    }

    fn on_mem_read(&mut self, addr: Address, size: u32) {
        if !self.has_on_mem_read {
            return;
        }
        let args = LuaMultiValue(vec![
            LuaValue::Int(u64_to_lua_int(addr.offset)),
            LuaValue::Int(i64::from(size)),
        ]);
        let res = self.engine.call("on_mem_read", args);
        self.handle_callback_result("on_mem_read", res);
    }

    fn on_mem_write(&mut self, addr: Address, size: u32) {
        if !self.has_on_mem_write {
            return;
        }
        let args = LuaMultiValue(vec![
            LuaValue::Int(u64_to_lua_int(addr.offset)),
            LuaValue::Int(i64::from(size)),
        ]);
        let res = self.engine.call("on_mem_write", args);
        self.handle_callback_result("on_mem_write", res);
    }

    fn on_mem_fault(&mut self, pc: Address, addr: Address, size: u32, is_write: bool) {
        if !self.has_on_fault {
            return;
        }
        let args = LuaMultiValue(vec![
            LuaValue::Int(u64_to_lua_int(pc.offset)),
            LuaValue::Int(u64_to_lua_int(addr.offset)),
            LuaValue::Int(i64::from(size)),
            LuaValue::Bool(is_write),
        ]);
        let res = self.engine.call("on_fault", args);
        self.handle_callback_result("on_fault", res);
    }

    fn take_pending_trap(&mut self) -> Option<EmuExit> {
        match self.pending_trap.lock() {
            Ok(mut g) => g.take(),
            Err(poisoned) => poisoned.into_inner().take(),
        }
    }
}

struct SyscallDesc {
    kind: &'static str,
    imm: u64,
}

fn describe_syscall(kind: SyscallKind) -> SyscallDesc {
    match kind {
        SyscallKind::Syscall => SyscallDesc {
            kind: "syscall",
            imm: 0,
        },
        SyscallKind::Swi(vec) => SyscallDesc {
            kind: "swi",
            imm: vec,
        },
        SyscallKind::Svc(imm) => SyscallDesc { kind: "svc", imm },
        SyscallKind::ArmSwi(imm) => SyscallDesc {
            kind: "arm_swi",
            imm,
        },
        SyscallKind::Ecall => SyscallDesc {
            kind: "ecall",
            imm: 0,
        },
    }
}

/// [`SyscallHandler`] delegating guest syscalls to a sandboxed Lua 5.4 callback with fallback.
///
/// The registered callback has signature `function(emu, kind, imm) ... end` where `kind` is one
/// of `"syscall"`, `"swi"`, `"svc"`, `"arm_swi"`, or `"ecall"`.
///
/// Supported return values:
/// - `gndli.Syscall.Continue` (or `nil` / legacy `"continue"`) -> `Ok(None)` (resume execution)
/// - `gndli.Syscall.exit(code)` (or legacy integer `code`) -> `Ok(Some(code as i32))` (exit via [`EmuExit::SyscallExit`])
/// - `gndli.Syscall.Unhandled` (or legacy `"unhandled"`) -> delegate to fallback handler (or [`EmuExit::HostTrap`])
/// - `gndli.Syscall.Halt` (or legacy `"halt"`) -> `Err(EmuExit::Halted)`
pub struct LuaSyscallHandler {
    engine: Arc<LuaEngine>,
    slot: Option<HandlerSlot>,
    snapshots: SnapshotStore,
    fallback: Option<Box<dyn SyscallHandler>>,
}

impl fmt::Debug for LuaSyscallHandler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LuaSyscallHandler")
            .field("engine", &self.engine)
            .field("has_handler", &self.slot.is_some())
            .field("has_fallback", &self.fallback.is_some())
            .finish()
    }
}

impl LuaSyscallHandler {
    /// Construct a [`LuaSyscallHandler`] backed by a fresh sandboxed [`LuaEngine`].
    pub fn new(config: LuaConfig) -> Result<Self, LuaError> {
        let engine = Arc::new(LuaEngine::new(config)?);
        Self::with_engine(engine)
    }

    /// Construct a [`LuaSyscallHandler`] sharing an existing [`LuaEngine`].
    pub fn with_engine(engine: Arc<LuaEngine>) -> Result<Self, LuaError> {
        let _bridge = engine.ensure_emu_bridge()?;
        Ok(Self {
            engine,
            slot: None,
            snapshots: SnapshotStore::default(),
            fallback: None,
        })
    }

    /// Install or replace the Lua syscall callback (`return function(emu, kind, imm) ... end`).
    pub fn set_handler(&mut self, source: &str) -> Result<(), LuaError> {
        let slot = self
            .engine
            .compile_handler_slot(SYSCALL_SLOT_PREFIX, source)?;
        if let Some(old_slot) = self.slot.replace(slot) {
            self.engine.remove_handler_slot(&old_slot)?;
        }
        Ok(())
    }

    /// Builder helper setting the Lua syscall callback.
    pub fn with_handler(mut self, source: &str) -> Result<Self, LuaError> {
        self.set_handler(source)?;
        Ok(self)
    }

    /// Builder helper attaching a fallback [`SyscallHandler`].
    #[must_use]
    pub fn with_fallback(mut self, fallback: Box<dyn SyscallHandler>) -> Self {
        self.fallback = Some(fallback);
        self
    }

    /// Replace or clear the fallback [`SyscallHandler`].
    pub fn set_fallback(&mut self, fallback: Option<Box<dyn SyscallHandler>>) {
        self.fallback = fallback;
    }

    /// Borrow the underlying shared [`LuaEngine`].
    #[must_use]
    pub const fn engine(&self) -> &Arc<LuaEngine> {
        &self.engine
    }

    /// Discard all in-callback `emu.snapshot()` CoW entries held by this handler.
    pub fn clear_snapshots(&mut self) {
        self.snapshots.clear();
    }

    fn delegate(
        &mut self,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        addr: Address,
        kind: SyscallKind,
        nondet: Option<&mut dyn NondetSource>,
    ) -> Result<Option<i32>, EmuExit> {
        match self.fallback.as_deref_mut() {
            Some(fb) => fb.handle_syscall(cpu, mmu, isa, addr, kind, nondet),
            None => Err(EmuExit::HostTrap(format!(
                "unhandled syscall {kind:?} at {addr}"
            ))),
        }
    }
}

impl SyscallHandler for LuaSyscallHandler {
    fn handle_syscall(
        &mut self,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        addr: Address,
        kind: SyscallKind,
        nondet: Option<&mut dyn NondetSource>,
    ) -> Result<Option<i32>, EmuExit> {
        let Some(slot) = self.slot.clone() else {
            return self.delegate(cpu, mmu, isa, addr, kind, nondet);
        };
        let desc = describe_syscall(kind);
        let req = EmuCallRequest {
            slot: &slot,
            pc: addr,
            args: &[],
            arg_values: &[],
            arg_varnodes: &[],
            extra_lua_args: vec![
                LuaValue::Bytes(desc.kind.as_bytes().to_vec()),
                LuaValue::Int(u64_to_lua_int(desc.imm)),
            ],
        };
        let result = self
            .engine
            .call_with_parts(req, cpu, mmu, isa, &mut self.snapshots)
            .map_err(|err| EmuExit::HostTrap(format!("Lua syscall handler at {addr}: {err}")))?;
        if let Some(decoded) = decode_syscall_table(&result.value) {
            return match decoded {
                Ok(DecodedSyscallSentinel::Continue) => Ok(None),
                Ok(DecodedSyscallSentinel::Unhandled) => {
                    self.delegate(cpu, mmu, isa, addr, kind, nondet)
                }
                Ok(DecodedSyscallSentinel::Halt) => Err(EmuExit::Halted),
                Ok(DecodedSyscallSentinel::Exit(code)) => Ok(Some(code)),
                Err(msg) => Err(EmuExit::HostTrap(format!(
                    "Lua syscall handler at {addr}: {msg}"
                ))),
            };
        }
        match result.value {
            LuaValue::Nil => Ok(None),
            LuaValue::Bytes(ref bytes) if bytes.as_slice() == CONTINUE_SENTINEL.as_bytes() => {
                Ok(None)
            }
            LuaValue::Bytes(ref bytes) if bytes.as_slice() == UNHANDLED_SENTINEL.as_bytes() => {
                self.delegate(cpu, mmu, isa, addr, kind, nondet)
            }
            LuaValue::Bytes(ref bytes) if bytes.as_slice() == HALT_SENTINEL.as_bytes() => {
                Err(EmuExit::Halted)
            }
            LuaValue::Int(code) => Ok(Some(code as i32)),
            other => Err(EmuExit::HostTrap(format!(
                "Lua syscall handler at {addr} returned unsupported type {}",
                other.type_name()
            ))),
        }
    }
}

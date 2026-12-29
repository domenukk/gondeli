// SPDX-License-Identifier: MIT OR Apache-2.0
//! SLEIGH `CALLOTHER` extension handler ([`LuaUserOpHandler`]) and JIT invalidation helper.

use core::fmt;
use std::collections::BTreeMap;
use std::sync::Arc;

use cit_lua::LuaValue;
use gndli_emu::{EmuExit, UserOpContext, UserOpHandler, UserOpOutcome, Value};
use gndli_jit::{INTERCEPT_CALLOTHER, JitEngine};
use gndli_sleigh::{ExecutionFidelity, UserOpId};
use gndli_system::Chip;

use crate::bridge::{SnapReader, SnapshotStore, write_len_prefixed_str, write_optional_bytes};
use crate::runtime::{
    EmuCallRequest, HandlerSlot, LuaConfig, LuaEngine, LuaError, MAX_STRING_BYTES_CAP,
    lua_int_to_u64,
};
use crate::runtime_sandbox::{DecodedUserOpSentinel, decode_userop_table};

/// Return string instructing [`LuaUserOpHandler`] to delegate to its fallback handler.
pub const UNHANDLED_SENTINEL: &str = "unhandled";

/// Return string instructing [`LuaUserOpHandler`] to halt emulation cleanly.
pub const HALT_SENTINEL: &str = "halt";

/// Return string instructing [`LuaUserOpHandler`] to flush instruction/decode caches.
pub const FLUSH_ICACHE_SENTINEL: &str = "flush_icache";

const USEROP_SLOT_PREFIX: &str = "userop";

/// Four-byte magic guarding deterministic [`LuaUserOpHandler`] snapshot payloads.
pub const USEROP_SNAPSHOT_MAGIC: &[u8; 4] = b"GLU1";

/// Maximum number of registered handlers permitted inside a [`LuaUserOpHandler`] snapshot.
pub const MAX_SNAPSHOT_USEROPS: usize = 4_096;

struct RegisteredUserOp {
    slot: HandlerSlot,
    source: String,
}

struct DecodedUserOpEntry {
    name: String,
    source: String,
}

/// [`UserOpHandler`] dispatching named SLEIGH `CALLOTHER` operations into sandboxed Lua 5.4.
///
/// Inside each callback, `emu` (passed both as the first argument and as a global table) exposes:
/// - `emu.reg_read(name)` / `emu.reg_write(name, val)` (64-bit integer)
/// - `emu.reg_read_bytes(name)` / `emu.reg_write_bytes(name, bytes)` (full width, incl. 128-bit+)
/// - `emu.mem_read(addr, len)` / `emu.mem_write(addr, bytes)`
/// - `emu.pc()` / `emu.set_pc(addr)` / `emu.icount()`
/// - `emu.arg(i)` / `emu.arg_bytes(i)` (1-based) and `emu.args` (1-based sequence table)
/// - `emu.arg_varnode(i)` (1-based table with `space`, `offset`, `size`, `space_name`, `reg_name`)
/// - `emu.call_arg(idx)` (0-based ABI call argument) / `emu.return_from_hook([val])`
/// - `emu.snapshot()` / `emu.restore(id)` (backed by `SoftMmu` CoW snapshots)
///
/// Supported Lua return values:
/// - `nil`: `UserOpOutcome::Continue(None)` (or [`UserOpOutcome::BranchTo`] if `emu.set_pc` ran)
/// - integer: `UserOpOutcome::Continue(Some(val))` truncated/zero-extended to `out_size`
/// - boolean: `UserOpOutcome::Continue(Some(val))` via [`Value::from_bool`]
/// - `gndli.UserOp.Unhandled` (or legacy `"unhandled"`): delegate to the fallback handler (or [`EmuExit::UnmodeledOp`])
/// - `gndli.UserOp.Halt` (or legacy `"halt"`): [`UserOpOutcome::Exit`] with [`EmuExit::Halted`]
/// - `gndli.UserOp.FlushIcache` (or legacy `"flush_icache"`): [`UserOpOutcome::FlushIcache`]
pub struct LuaUserOpHandler {
    engine: Arc<LuaEngine>,
    handlers: BTreeMap<String, RegisteredUserOp>,
    snapshots: SnapshotStore,
    fallback: Option<Box<dyn UserOpHandler>>,
    fidelity: ExecutionFidelity,
    mem_modified: bool,
}

impl fmt::Debug for LuaUserOpHandler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LuaUserOpHandler")
            .field("engine", &self.engine)
            .field("registered", &self.handlers.keys().collect::<Vec<_>>())
            .field("has_fallback", &self.fallback.is_some())
            .field("fidelity", &self.fidelity)
            .finish()
    }
}

impl LuaUserOpHandler {
    /// Construct a [`LuaUserOpHandler`] backed by a fresh sandboxed [`LuaEngine`].
    pub fn new(config: LuaConfig) -> Result<Self, LuaError> {
        let engine = Arc::new(LuaEngine::new(config)?);
        Self::with_engine(engine)
    }

    /// Construct a [`LuaUserOpHandler`] sharing an existing [`LuaEngine`].
    pub fn with_engine(engine: Arc<LuaEngine>) -> Result<Self, LuaError> {
        let _bridge = engine.ensure_emu_bridge()?;
        Ok(Self {
            engine,
            handlers: BTreeMap::new(),
            snapshots: SnapshotStore::default(),
            fallback: None,
            fidelity: ExecutionFidelity::Behavioral,
            mem_modified: false,
        })
    }

    /// Attach a fallback [`UserOpHandler`] invoked for unregistered ops or `"unhandled"` returns.
    #[must_use]
    pub fn with_fallback(mut self, fallback: Box<dyn UserOpHandler>) -> Self {
        self.fallback = Some(fallback);
        self
    }

    /// Replace or clear the fallback [`UserOpHandler`].
    pub fn set_fallback(&mut self, fallback: Option<Box<dyn UserOpHandler>>) {
        self.fallback = fallback;
    }

    /// Override the [`ExecutionFidelity`] recorded when a Lua userop handles an instruction.
    #[must_use]
    pub const fn with_fidelity(mut self, fidelity: ExecutionFidelity) -> Self {
        self.fidelity = fidelity;
        self
    }

    /// Borrow the underlying shared [`LuaEngine`].
    #[must_use]
    pub const fn engine(&self) -> &Arc<LuaEngine> {
        &self.engine
    }

    /// Register a Lua handler for SLEIGH userop `name`.
    ///
    /// `source` must be a Lua chunk returning `function(emu) ... end`. It is compiled once and
    /// reused on every invocation (re-registering `name` replaces the previous handler).
    pub fn register(&mut self, name: impl Into<String>, source: &str) -> Result<(), LuaError> {
        let key = name.into();
        if key.trim().is_empty() {
            return Err(LuaError::InvalidConfig(
                "userop name must not be empty".to_string(),
            ));
        }
        let slot = self
            .engine
            .compile_handler_slot(USEROP_SLOT_PREFIX, source)?;
        let entry = RegisteredUserOp {
            slot,
            source: source.to_string(),
        };
        if let Some(old) = self.handlers.insert(key, entry) {
            self.engine.remove_handler_slot(&old.slot)?;
        }
        Ok(())
    }

    /// Register a Lua handler for SLEIGH userop `name` using a bare function body.
    ///
    /// Equivalent to wrapping `body` in `return function(emu)\n<body>\nend`.
    pub fn register_body(&mut self, name: impl Into<String>, body: &str) -> Result<(), LuaError> {
        let wrapped = format!("return function(emu)\n{body}\nend");
        self.register(name, &wrapped)
    }

    /// Remove a previously registered handler for `name`, returning `true` if one existed.
    pub fn unregister(&mut self, name: &str) -> Result<bool, LuaError> {
        let Some(old) = self.handlers.remove(name) else {
            return Ok(false);
        };
        self.engine.remove_handler_slot(&old.slot)?;
        Ok(true)
    }

    /// Return `true` if a Lua handler is registered for `name`.
    #[must_use]
    pub fn has_handler(&self, name: &str) -> bool {
        self.handlers.contains_key(name)
    }

    /// Return the number of registered Lua userop handlers.
    #[must_use]
    pub fn len(&self) -> usize {
        self.handlers.len()
    }

    /// Return `true` if no Lua userop handlers are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.handlers.is_empty()
    }

    /// Return `true` if a fallback [`UserOpHandler`] is attached.
    #[must_use]
    pub fn has_fallback(&self) -> bool {
        self.fallback.is_some()
    }

    /// Return the configured [`ExecutionFidelity`].
    #[must_use]
    pub const fn fidelity(&self) -> ExecutionFidelity {
        self.fidelity
    }

    /// Return all registered userop names in deterministic sorted order.
    #[must_use]
    pub fn registered_names(&self) -> Vec<&str> {
        self.handlers.keys().map(String::as_str).collect()
    }

    /// Return the number of live `emu.snapshot()` CoW snapshots held by this handler.
    #[must_use]
    pub fn snapshot_store_len(&self) -> usize {
        self.snapshots.len()
    }

    /// Discard all in-callback `emu.snapshot()` CoW entries held by this handler.
    pub fn clear_snapshots(&mut self) {
        self.snapshots.clear();
    }

    /// Return `true` if any userop callback wrote memory via `emu.mem_write` or restored memory
    /// via `emu.restore` since the last [`Self::take_mem_modified`].
    #[must_use]
    pub const fn mem_modified(&self) -> bool {
        self.mem_modified
    }

    /// Return and clear whether any userop callback modified guest memory.
    pub const fn take_mem_modified(&mut self) -> bool {
        core::mem::replace(&mut self.mem_modified, false)
    }

    /// Serialize registered handler definitions, [`ExecutionFidelity`], and optional Lua state
    /// (via global `on_snapshot()` / `on_restore(bytes)` if both are defined on the engine) into
    /// a canonical, deterministic byte vector.
    ///
    /// Note: in-flight `emu.snapshot()` CoW entries are not included and are cleared on restore.
    pub fn snapshot(&self) -> Result<Vec<u8>, LuaError> {
        if self.handlers.len() > MAX_SNAPSHOT_USEROPS {
            return Err(LuaError::InvalidConfig(format!(
                "userop handler count {} exceeds snapshot limit {MAX_SNAPSHOT_USEROPS}",
                self.handlers.len()
            )));
        }
        let user_state = self.engine.capture_optional_state()?;
        let mut out = Vec::new();
        out.extend_from_slice(USEROP_SNAPSHOT_MAGIC);
        out.push(encode_fidelity(self.fidelity));
        out.extend_from_slice(&(self.handlers.len() as u32).to_le_bytes());
        for (name, entry) in &self.handlers {
            write_len_prefixed_str(&mut out, name, "userop name")?;
            write_len_prefixed_str(&mut out, &entry.source, "userop source")?;
        }
        write_optional_bytes(&mut out, user_state.as_deref(), "userop lua state")?;
        Ok(out)
    }

    /// Restore registered handlers, [`ExecutionFidelity`], and optional Lua state from bytes
    /// produced by [`Self::snapshot`]. Leaves existing handlers untouched if decoding or
    /// compilation fails.
    pub fn restore(&mut self, data: &[u8]) -> Result<(), LuaError> {
        let mut reader = SnapReader::new(data);
        if reader.read_exact(4, "magic")? != USEROP_SNAPSHOT_MAGIC {
            return Err(LuaError::InvalidConfig(
                "invalid LuaUserOpHandler snapshot magic".to_string(),
            ));
        }
        let fidelity = decode_fidelity(reader.read_u8("fidelity")?)?;
        let count = reader.read_u32("handler count")? as usize;
        if count > MAX_SNAPSHOT_USEROPS {
            return Err(LuaError::InvalidConfig(format!(
                "userop snapshot handler count {count} exceeds limit {MAX_SNAPSHOT_USEROPS}"
            )));
        }
        let max_src = self
            .engine
            .config()
            .max_memory_bytes
            .min(MAX_STRING_BYTES_CAP);
        let mut decoded = Vec::with_capacity(count.min(data.len()));
        let mut prev_name: Option<String> = None;
        for _ in 0..count {
            let name = reader.read_string(max_src, "userop name")?;
            if name.trim().is_empty() {
                return Err(LuaError::InvalidConfig(
                    "snapshot contains empty userop name".to_string(),
                ));
            }
            if let Some(ref prev) = prev_name
                && &name <= prev
            {
                return Err(LuaError::InvalidConfig(
                    "userop snapshot entries are unsorted or duplicated".to_string(),
                ));
            }
            let source = reader.read_string(max_src, "userop source")?;
            prev_name = Some(name.clone());
            decoded.push(DecodedUserOpEntry { name, source });
        }
        let user_state = reader.read_optional_bytes(max_src, "userop lua state")?;
        reader.finish()?;

        if user_state.is_some() && !self.engine.has_function("on_restore")? {
            return Err(LuaError::NotFound(
                "snapshot contains Lua state payload but `on_restore` is not defined".to_string(),
            ));
        }
        let sources: Vec<&str> = decoded.iter().map(|item| item.source.as_str()).collect();
        self.engine
            .validate_handler_sources(USEROP_SLOT_PREFIX, &sources)?;
        self.engine.restore_optional_state(user_state)?;

        let mut compiled = BTreeMap::new();
        for item in decoded {
            match self
                .engine
                .compile_handler_slot(USEROP_SLOT_PREFIX, &item.source)
            {
                Ok(slot) => {
                    let _prev = compiled.insert(
                        item.name,
                        RegisteredUserOp {
                            slot,
                            source: item.source,
                        },
                    );
                }
                Err(err) => {
                    for entry in compiled.into_values() {
                        let _cleanup = self.engine.remove_handler_slot(&entry.slot);
                    }
                    return Err(err);
                }
            }
        }
        let old = core::mem::replace(&mut self.handlers, compiled);
        for entry in old.into_values() {
            let _cleanup = self.engine.remove_handler_slot(&entry.slot);
        }
        self.fidelity = fidelity;
        self.snapshots.clear();
        Ok(())
    }

    fn delegate(
        &mut self,
        user_op: UserOpId,
        name: &str,
        args: &[Value],
        out_size: Option<u8>,
        ctx: &mut UserOpContext<'_>,
    ) -> Result<UserOpOutcome, EmuExit> {
        match self.fallback.as_deref_mut() {
            Some(fb) => fb.handle(user_op, name, args, out_size, ctx),
            None => Err(EmuExit::UnmodeledOp {
                user_op,
                name: name.to_string(),
                addr: ctx.addr,
            }),
        }
    }
}

impl UserOpHandler for LuaUserOpHandler {
    fn handle(
        &mut self,
        user_op: UserOpId,
        name: &str,
        args: &[Value],
        out_size: Option<u8>,
        ctx: &mut UserOpContext<'_>,
    ) -> Result<UserOpOutcome, EmuExit> {
        let Some(slot) = self.handlers.get(name).map(|e| e.slot.clone()) else {
            return self.delegate(user_op, name, args, out_size, ctx);
        };
        let args_u64: Vec<u64> = args.iter().map(Value::as_u64).collect();
        let req = EmuCallRequest {
            slot: &slot,
            pc: ctx.addr,
            args: &args_u64,
            arg_values: args,
            arg_varnodes: ctx.arg_varnodes,
            extra_lua_args: Vec::new(),
        };
        let result = self
            .engine
            .call_with_parts(req, ctx.cpu, ctx.mmu, ctx.isa, &mut self.snapshots)
            .map_err(|err| {
                EmuExit::HostTrap(format!("Lua userop `{name}` at {}: {err}", ctx.addr))
            })?;
        self.mem_modified |= result.exit.mem_modified;
        if result.exit.mem_modified {
            ctx.mmu.bump_icache_epoch();
        }
        if let Some(decoded) = decode_userop_table(&result.value) {
            return match decoded {
                Ok(DecodedUserOpSentinel::Unhandled) => {
                    self.delegate(user_op, name, args, out_size, ctx)
                }
                Ok(DecodedUserOpSentinel::Halt) => {
                    ctx.fidelity.record(name, self.fidelity);
                    Ok(UserOpOutcome::Exit(EmuExit::Halted))
                }
                Ok(DecodedUserOpSentinel::FlushIcache) => {
                    ctx.fidelity.record(name, self.fidelity);
                    ctx.mmu.bump_icache_epoch();
                    Ok(UserOpOutcome::FlushIcache)
                }
                Err(msg) => Err(EmuExit::HostTrap(format!(
                    "Lua userop `{name}` at {}: {msg}",
                    ctx.addr
                ))),
            };
        }
        match result.value {
            LuaValue::Bytes(ref bytes) if bytes.as_slice() == UNHANDLED_SENTINEL.as_bytes() => {
                self.delegate(user_op, name, args, out_size, ctx)
            }
            LuaValue::Bytes(ref bytes) if bytes.as_slice() == HALT_SENTINEL.as_bytes() => {
                ctx.fidelity.record(name, self.fidelity);
                Ok(UserOpOutcome::Exit(EmuExit::Halted))
            }
            LuaValue::Bytes(ref bytes) if bytes.as_slice() == FLUSH_ICACHE_SENTINEL.as_bytes() => {
                ctx.fidelity.record(name, self.fidelity);
                ctx.mmu.bump_icache_epoch();
                Ok(UserOpOutcome::FlushIcache)
            }
            LuaValue::Nil => {
                ctx.fidelity.record(name, self.fidelity);
                if result.exit.pc_modified {
                    Ok(UserOpOutcome::BranchTo(result.exit.new_pc))
                } else if result.exit.mem_modified {
                    Ok(UserOpOutcome::FlushIcache)
                } else {
                    Ok(UserOpOutcome::Continue(None))
                }
            }
            LuaValue::Int(val) => {
                ctx.fidelity.record(name, self.fidelity);
                if out_size.is_none() {
                    if result.exit.pc_modified {
                        return Ok(UserOpOutcome::BranchTo(result.exit.new_pc));
                    }
                    if result.exit.mem_modified {
                        return Ok(UserOpOutcome::FlushIcache);
                    }
                } else if result.exit.pc_modified && result.exit.new_pc == ctx.addr {
                    return Ok(UserOpOutcome::BranchTo(result.exit.new_pc));
                }
                let width = out_size.unwrap_or(8);
                Ok(UserOpOutcome::Continue(Some(Value::from_u64(
                    lua_int_to_u64(val),
                    width,
                ))))
            }
            LuaValue::Bool(flag) => {
                ctx.fidelity.record(name, self.fidelity);
                if out_size.is_none() {
                    if result.exit.pc_modified {
                        return Ok(UserOpOutcome::BranchTo(result.exit.new_pc));
                    }
                    if result.exit.mem_modified {
                        return Ok(UserOpOutcome::FlushIcache);
                    }
                } else if result.exit.pc_modified && result.exit.new_pc == ctx.addr {
                    return Ok(UserOpOutcome::BranchTo(result.exit.new_pc));
                }
                let width = out_size.unwrap_or(1);
                Ok(UserOpOutcome::Continue(Some(Value::from_bool(flag, width))))
            }
            other => Err(EmuExit::HostTrap(format!(
                "Lua userop `{name}` at {} returned unsupported type {}",
                ctx.addr,
                other.type_name()
            ))),
        }
    }
}

fn encode_fidelity(fidelity: ExecutionFidelity) -> u8 {
    match fidelity {
        ExecutionFidelity::Architectural => 0,
        ExecutionFidelity::Behavioral => 1,
        ExecutionFidelity::Stubbed => 2,
        ExecutionFidelity::Unmodeled => 3,
    }
}

fn decode_fidelity(tag: u8) -> Result<ExecutionFidelity, LuaError> {
    match tag {
        0 => Ok(ExecutionFidelity::Architectural),
        1 => Ok(ExecutionFidelity::Behavioral),
        2 => Ok(ExecutionFidelity::Stubbed),
        3 => Ok(ExecutionFidelity::Unmodeled),
        other => Err(LuaError::InvalidConfig(format!(
            "invalid ExecutionFidelity tag {other} in snapshot"
        ))),
    }
}

/// Configure `jit` so custom Lua `CALLOTHER` handlers are never bypassed by inline JIT lowering.
///
/// Sets [`INTERCEPT_CALLOTHER`] on `jit`'s intercept mask (preserving all other bits) and calls
/// [`JitEngine::bump_callother_epoch`]. Returns the updated epoch counter.
pub fn configure_jit_for_lua_userops(jit: &mut JitEngine) -> u32 {
    let mask = jit.intercept_mask() | INTERCEPT_CALLOTHER;
    jit.set_intercept_mask(mask);
    jit.bump_callother_epoch()
}

/// Install a [`LuaUserOpHandler`] onto `chip` as a guarded overlay wrapping `chip`'s live
/// internal `SysUserOpHandler` (preserving `PrivGuard`, CP15, MSR, CSR, `syscall`/`sysret`,
/// `swapgs`, and `PSCI`/`SBI`) and updating `chip`'s [`JitEngine`] intercept mask if attached.
pub fn install_lua_userop_overlay(chip: &mut Chip, handler: LuaUserOpHandler) {
    chip.install_user_op_overlay(|fallback| Box::new(handler.with_fallback(fallback)));
}

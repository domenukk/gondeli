// SPDX-License-Identifier: MIT OR Apache-2.0
//! Emulator code/block hook runtime, `CodeInjector` adapter, and `LuaSyscallHandler`.

use core::fmt;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use cit_lua::LuaValue;
use gndli_core::{Address, AddressSpaceId};
use gndli_emu::{EmuExit, Emulator};
use gndli_jit::JitEngine;
use gndli_sleigh::{DecodedInst, PcodeOp};
use serde::{Deserialize, Serialize};

use crate::bridge::{
    SnapReader, SnapshotStore, WrittenRange, write_len_prefixed_str, write_optional_bytes,
};
pub use crate::hooks_adapters::{LuaCodeInjector, LuaErrorSlot, LuaSyscallHandler};
use crate::runtime::{
    EmuCallRequest, HandlerSlot, LuaConfig, LuaEngine, LuaError, MAX_STRING_BYTES_CAP,
    u64_to_lua_int,
};
use crate::runtime_sandbox::decode_action_table;

const HOOK_SLOT_PREFIX: &str = "hook";
pub(crate) const CONTINUE_SENTINEL: &str = "continue";
const STOP_SENTINEL: &str = "stop";
const SKIP_SENTINEL: &str = "skip";

/// Four-byte magic guarding deterministic [`LuaHookRegistry`] snapshot payloads.
pub const HOOK_SNAPSHOT_MAGIC: &[u8; 4] = b"GLH1";

/// Maximum number of hooks permitted inside a [`LuaHookRegistry`] snapshot.
pub const MAX_SNAPSHOT_HOOKS: usize = 4_096;

/// Opaque identifier of a hook registered in [`LuaHookRegistry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct HookId(u64);

impl HookId {
    /// Return the underlying monotonic identifier.
    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// Control-flow decision returned by a Lua code or block hook.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HookAction {
    /// Continue executing the hooked instruction (or the newly assigned PC if redirected).
    Continue,
    /// Stop the hook-driven emulation loop immediately at the hooked instruction.
    Stop,
    /// Skip the hooked instruction by advancing PC to its sequential fall-through address.
    Skip,
}

/// Trigger condition for a hook inside [`LuaHookRegistry`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum HookKind {
    /// Fire before executing the instruction at `addr`.
    Address {
        /// Exact guest offset in the default address space.
        addr: u64,
    },
    /// Fire before executing any instruction in `[start, end_exclusive)`.
    Range {
        /// Inclusive start offset.
        start: u64,
        /// Exclusive end offset (`start < end_exclusive`).
        end_exclusive: u64,
    },
    /// Fire at the entry of each executed basic block.
    Block,
}

/// Outcome returned by [`LuaHookRegistry::run`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HookRunOutcome {
    /// Underlying emulator terminated with `EmuExit`.
    Completed(EmuExit),
    /// A Lua hook returned [`HookAction::Stop`] before executing `addr`.
    StoppedByHook {
        /// Identifier of the hook that requested the stop.
        hook: HookId,
        /// Address where execution stopped.
        addr: Address,
    },
}

struct TempBreakpointGuard<'a> {
    emu: &'a mut Emulator,
    jit: Option<&'a mut JitEngine>,
    added: Vec<Address>,
}

impl Drop for TempBreakpointGuard<'_> {
    fn drop(&mut self) {
        for bp in self.added.drain(..) {
            let _removed = self.emu.remove_breakpoint(bp);
            if let Some(ref mut jit) = self.jit {
                let _disarmed = jit.disable_breakpoint(bp);
            }
        }
    }
}

struct RegisteredHook {
    kind: HookKind,
    slot: HandlerSlot,
    source: String,
    enabled: bool,
}

struct DecodedHookEntry {
    id: HookId,
    kind: HookKind,
    enabled: bool,
    source: String,
}

struct HookDispatchOutcome {
    action: HookAction,
    stopped_by: Option<HookId>,
    pc_redirected: bool,
    mem_modified: bool,
    requires_full_flush: bool,
    written_ranges: Vec<WrittenRange>,
}

struct HookMatch {
    id: HookId,
    slot: HandlerSlot,
}

struct BreakpointSets<'a> {
    hook_addrs: &'a BTreeSet<Address>,
    user_bps: &'a BTreeSet<Address>,
}

/// Registry and execution driver for Lua 5.4 address, range, and block emulator hooks.
///
/// Exact-address-only hook sets install temporary breakpoints on [`Emulator`] and execute full
/// runs between hits; adding any range or block hook switches to deterministic single-instruction
/// dispatch with block-entry tracking. Every callback receives the live `emu` bridge (registers,
/// RAM, `pc`, `set_pc`, `icount`, and CoW `snapshot`/`restore`).
///
/// Supported hook return values:
/// - `gndli.Action.Continue` (or `emu.Action.Continue`), `nil`, `true`, or legacy `"continue"` -> [`HookAction::Continue`]
/// - `gndli.Action.Stop` (or `emu.Action.Stop`), `false`, or legacy `"stop"` -> [`HookAction::Stop`]
/// - `gndli.Action.Skip` (or `emu.Action.Skip`) or legacy `"skip"` -> [`HookAction::Skip`]
pub struct LuaHookRegistry {
    engine: Arc<LuaEngine>,
    hooks: BTreeMap<HookId, RegisteredHook>,
    snapshots: SnapshotStore,
    next_id: u64,
    mem_modified: bool,
}

impl fmt::Debug for LuaHookRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LuaHookRegistry")
            .field("engine", &self.engine)
            .field("hook_count", &self.hooks.len())
            .finish()
    }
}

impl LuaHookRegistry {
    /// Create a [`LuaHookRegistry`] backed by a fresh sandboxed [`LuaEngine`].
    pub fn new(config: LuaConfig) -> Result<Self, LuaError> {
        let engine = Arc::new(LuaEngine::new(config)?);
        Self::with_engine(engine)
    }

    /// Create a [`LuaHookRegistry`] sharing an existing [`LuaEngine`].
    pub fn with_engine(engine: Arc<LuaEngine>) -> Result<Self, LuaError> {
        let _bridge = engine.ensure_emu_bridge()?;
        Ok(Self {
            engine,
            hooks: BTreeMap::new(),
            snapshots: SnapshotStore::default(),
            next_id: 1,
            mem_modified: false,
        })
    }

    /// Borrow the underlying shared [`LuaEngine`].
    #[must_use]
    pub const fn engine(&self) -> &Arc<LuaEngine> {
        &self.engine
    }

    /// Register a hook firing before the instruction at exact guest offset `addr`.
    ///
    /// `source` must return `function(emu, addr) ... end`.
    pub fn add_code_hook(&mut self, addr: u64, source: &str) -> Result<HookId, LuaError> {
        self.insert_hook(HookKind::Address { addr }, source)
    }

    /// Register a hook firing before any instruction in `[start, end_exclusive)`.
    ///
    /// `source` must return `function(emu, addr) ... end`.
    pub fn add_range_hook(
        &mut self,
        start: u64,
        end_exclusive: u64,
        source: &str,
    ) -> Result<HookId, LuaError> {
        if start >= end_exclusive {
            return Err(LuaError::InvalidConfig(format!(
                "hook range [{start:#x}, {end_exclusive:#x}) must be non-empty"
            )));
        }
        self.insert_hook(
            HookKind::Range {
                start,
                end_exclusive,
            },
            source,
        )
    }

    /// Register a hook firing on entry to every executed basic block.
    ///
    /// `source` must return `function(emu, addr) ... end`.
    pub fn add_block_hook(&mut self, source: &str) -> Result<HookId, LuaError> {
        self.insert_hook(HookKind::Block, source)
    }

    /// Remove a hook by [`HookId`], returning `true` if it was present.
    pub fn remove_hook(&mut self, id: HookId) -> Result<bool, LuaError> {
        let Some(removed) = self.hooks.remove(&id) else {
            return Ok(false);
        };
        self.engine.remove_handler_slot(&removed.slot)?;
        Ok(true)
    }

    /// Enable or disable an existing hook, returning `true` if it was present.
    pub fn set_enabled(&mut self, id: HookId, enabled: bool) -> bool {
        if let Some(entry) = self.hooks.get_mut(&id) {
            entry.enabled = enabled;
            true
        } else {
            false
        }
    }

    /// Return the total number of registered hooks (enabled and disabled).
    #[must_use]
    pub fn len(&self) -> usize {
        self.hooks.len()
    }

    /// Return `true` when no hooks are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.hooks.is_empty()
    }

    /// Return whether hook `id` exists and is currently enabled.
    #[must_use]
    pub fn is_enabled(&self, id: HookId) -> Option<bool> {
        self.hooks.get(&id).map(|h| h.enabled)
    }

    /// Return the number of live `emu.snapshot()` CoW snapshots held by this registry.
    #[must_use]
    pub fn snapshot_store_len(&self) -> usize {
        self.snapshots.len()
    }

    /// Discard all in-callback `emu.snapshot()` CoW entries held by this registry.
    pub fn clear_snapshots(&mut self) {
        self.snapshots.clear();
    }

    /// Return `true` if any hook callback wrote memory via `emu.mem_write` or restored memory via
    /// `emu.restore` since the last [`Self::take_mem_modified`].
    #[must_use]
    pub const fn mem_modified(&self) -> bool {
        self.mem_modified
    }

    /// Return and clear whether any hook callback modified guest memory.
    pub const fn take_mem_modified(&mut self) -> bool {
        core::mem::replace(&mut self.mem_modified, false)
    }

    /// Serialize all hook registrations (`HookId`, `HookKind`, `enabled`, source), `next_id`,
    /// and optional Lua state (via global `on_snapshot()` / `on_restore(bytes)` if both are
    /// defined on the engine) into a canonical, deterministic byte vector.
    ///
    /// Note: in-flight `emu.snapshot()` CoW entries are not included and are cleared on restore.
    pub fn snapshot(&self) -> Result<Vec<u8>, LuaError> {
        if self.hooks.len() > MAX_SNAPSHOT_HOOKS {
            return Err(LuaError::InvalidConfig(format!(
                "hook count {} exceeds snapshot limit {MAX_SNAPSHOT_HOOKS}",
                self.hooks.len()
            )));
        }
        let user_state = self.engine.capture_optional_state()?;
        let mut out = Vec::new();
        out.extend_from_slice(HOOK_SNAPSHOT_MAGIC);
        out.extend_from_slice(&self.next_id.to_le_bytes());
        out.extend_from_slice(&(self.hooks.len() as u32).to_le_bytes());
        for (&id, entry) in &self.hooks {
            out.extend_from_slice(&id.0.to_le_bytes());
            match entry.kind {
                HookKind::Address { addr } => {
                    out.push(0);
                    out.extend_from_slice(&addr.to_le_bytes());
                }
                HookKind::Range {
                    start,
                    end_exclusive,
                } => {
                    out.push(1);
                    out.extend_from_slice(&start.to_le_bytes());
                    out.extend_from_slice(&end_exclusive.to_le_bytes());
                }
                HookKind::Block => {
                    out.push(2);
                }
            }
            out.push(u8::from(entry.enabled));
            write_len_prefixed_str(&mut out, &entry.source, "hook source")?;
        }
        write_optional_bytes(&mut out, user_state.as_deref(), "hook lua state")?;
        Ok(out)
    }

    /// Restore hook registrations, `next_id`, and optional Lua state from bytes produced by
    /// [`Self::snapshot`]. Leaves existing hooks untouched if decoding or compilation fails.
    pub fn restore(&mut self, data: &[u8]) -> Result<(), LuaError> {
        let mut reader = SnapReader::new(data);
        if reader.read_exact(4, "magic")? != HOOK_SNAPSHOT_MAGIC {
            return Err(LuaError::InvalidConfig(
                "invalid LuaHookRegistry snapshot magic".to_string(),
            ));
        }
        let next_id = reader.read_u64("next_id")?;
        let count = reader.read_u32("hook count")? as usize;
        if count > MAX_SNAPSHOT_HOOKS {
            return Err(LuaError::InvalidConfig(format!(
                "hook snapshot count {count} exceeds limit {MAX_SNAPSHOT_HOOKS}"
            )));
        }
        let max_src = self
            .engine
            .config()
            .max_memory_bytes
            .min(MAX_STRING_BYTES_CAP);
        let mut decoded = Vec::with_capacity(count.min(data.len()));
        let mut prev_id: Option<u64> = None;
        for _ in 0..count {
            let raw_id = reader.read_u64("hook id")?;
            if raw_id == 0 {
                return Err(LuaError::InvalidConfig(
                    "hook snapshot contains reserved HookId(0)".to_string(),
                ));
            }
            if let Some(prev) = prev_id
                && raw_id <= prev
            {
                return Err(LuaError::InvalidConfig(
                    "hook snapshot ids are unsorted or duplicated".to_string(),
                ));
            }
            let kind = match reader.read_u8("hook kind")? {
                0 => HookKind::Address {
                    addr: reader.read_u64("hook addr")?,
                },
                1 => {
                    let start = reader.read_u64("hook start")?;
                    let end_exclusive = reader.read_u64("hook end")?;
                    if start >= end_exclusive {
                        return Err(LuaError::InvalidConfig(format!(
                            "hook snapshot range [{start:#x}, {end_exclusive:#x}) is empty"
                        )));
                    }
                    HookKind::Range {
                        start,
                        end_exclusive,
                    }
                }
                2 => HookKind::Block,
                tag => {
                    return Err(LuaError::InvalidConfig(format!(
                        "invalid hook kind tag {tag} in snapshot"
                    )));
                }
            };
            let enabled = match reader.read_u8("hook enabled")? {
                0 => false,
                1 => true,
                tag => {
                    return Err(LuaError::InvalidConfig(format!(
                        "invalid hook enabled flag {tag} in snapshot"
                    )));
                }
            };
            let source = reader.read_string(max_src, "hook source")?;
            prev_id = Some(raw_id);
            decoded.push(DecodedHookEntry {
                id: HookId(raw_id),
                kind,
                enabled,
                source,
            });
        }
        let user_state = reader.read_optional_bytes(max_src, "hook lua state")?;
        reader.finish()?;
        if let Some(max_id) = prev_id
            && next_id <= max_id
        {
            return Err(LuaError::InvalidConfig(format!(
                "hook snapshot next_id {next_id} must exceed max hook id {max_id}"
            )));
        }

        if user_state.is_some() && !self.engine.has_function("on_restore")? {
            return Err(LuaError::NotFound(
                "snapshot contains Lua state payload but `on_restore` is not defined".to_string(),
            ));
        }
        let sources: Vec<&str> = decoded.iter().map(|item| item.source.as_str()).collect();
        self.engine
            .validate_handler_sources(HOOK_SLOT_PREFIX, &sources)?;
        self.engine.restore_optional_state(user_state)?;

        let mut compiled = BTreeMap::new();
        for item in decoded {
            match self
                .engine
                .compile_handler_slot(HOOK_SLOT_PREFIX, &item.source)
            {
                Ok(slot) => {
                    let _prev = compiled.insert(
                        item.id,
                        RegisteredHook {
                            kind: item.kind,
                            slot,
                            source: item.source,
                            enabled: item.enabled,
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
        let old = core::mem::replace(&mut self.hooks, compiled);
        for entry in old.into_values() {
            let _cleanup = self.engine.remove_handler_slot(&entry.slot);
        }
        self.next_id = next_id.max(1);
        self.snapshots.clear();
        Ok(())
    }

    /// Execute up to `max_insns` instructions on `emu`, firing all matching enabled hooks.
    pub fn run(&mut self, emu: &mut Emulator, max_insns: u64) -> Result<HookRunOutcome, LuaError> {
        self.run_inner(emu, None, max_insns)
    }

    /// Execute up to `max_insns` instructions on `emu` under `jit` when only exact-address hooks
    /// are enabled, falling back to stepped execution whenever range or block hooks are enabled.
    ///
    /// Temporary hook breakpoints are armed via [`JitEngine::enable_breakpoint`] and disarmed on
    /// exit. Any guest memory mutated via `emu.mem_write` or restored via `emu.restore` inside a
    /// hook clears `emu`'s decode cache and invalidates (or flushes) `jit`.
    pub fn run_jit(
        &mut self,
        emu: &mut Emulator,
        jit: &mut JitEngine,
        max_insns: u64,
    ) -> Result<HookRunOutcome, LuaError> {
        self.run_inner(emu, Some(jit), max_insns)
    }

    fn run_inner(
        &mut self,
        emu: &mut Emulator,
        jit: Option<&mut JitEngine>,
        max_insns: u64,
    ) -> Result<HookRunOutcome, LuaError> {
        if max_insns == 0 {
            return Ok(HookRunOutcome::Completed(EmuExit::StepLimit));
        }
        if emu.cpu().halted {
            return Ok(HookRunOutcome::Completed(EmuExit::Halted));
        }
        let needs_stepping = self
            .hooks
            .values()
            .any(|h| h.enabled && matches!(h.kind, HookKind::Range { .. } | HookKind::Block));
        if needs_stepping {
            self.run_stepped(emu, jit, max_insns)
        } else {
            self.run_with_breakpoints(emu, jit, max_insns)
        }
    }

    fn insert_hook(&mut self, kind: HookKind, source: &str) -> Result<HookId, LuaError> {
        let slot = self.engine.compile_handler_slot(HOOK_SLOT_PREFIX, source)?;
        let id = HookId(self.next_id);
        self.next_id = self.next_id.wrapping_add(1);
        let _prev = self.hooks.insert(
            id,
            RegisteredHook {
                kind,
                slot,
                source: source.to_string(),
                enabled: true,
            },
        );
        Ok(id)
    }

    fn run_with_breakpoints(
        &mut self,
        emu: &mut Emulator,
        jit: Option<&mut JitEngine>,
        max_insns: u64,
    ) -> Result<HookRunOutcome, LuaError> {
        let space = emu.isa_info().default_space;
        let mut guard = TempBreakpointGuard {
            emu,
            jit,
            added: Vec::new(),
        };
        let mut hook_addrs = BTreeSet::new();
        let mut user_bps = BTreeSet::new();
        for entry in self.hooks.values() {
            if entry.enabled
                && let HookKind::Address { addr } = entry.kind
            {
                let target = Address::new(space, addr);
                if hook_addrs.insert(target) {
                    if guard.emu.has_breakpoint(target) {
                        let _inserted = user_bps.insert(target);
                    } else {
                        guard.emu.add_breakpoint(target);
                        guard.added.push(target);
                        if let Some(ref mut engine) = guard.jit {
                            let _armed = engine.enable_breakpoint(target).map_err(|err| {
                                LuaError::Runtime(format!("JIT breakpoint error: {err}"))
                            })?;
                        }
                    }
                }
            }
        }
        let bps = BreakpointSets {
            hook_addrs: &hook_addrs,
            user_bps: &user_bps,
        };
        self.run_bp_loop(guard.emu, guard.jit.as_deref_mut(), max_insns, space, &bps)
    }

    fn run_bp_loop(
        &mut self,
        emu: &mut Emulator,
        mut jit: Option<&mut JitEngine>,
        max_insns: u64,
        default_space: AddressSpaceId,
        bps: &BreakpointSets<'_>,
    ) -> Result<HookRunOutcome, LuaError> {
        let mut remaining = max_insns;
        while remaining > 0 {
            let before_icount = emu.icount();
            let exit = match jit.as_deref_mut() {
                Some(engine) => engine
                    .run(emu, remaining)
                    .map_err(|err| LuaError::Runtime(format!("JIT execution failed: {err}")))?,
                None => emu.run(remaining),
            };
            let executed = emu.icount().saturating_sub(before_icount);
            remaining = remaining.saturating_sub(executed);
            match exit {
                EmuExit::Breakpoint(pc) if bps.hook_addrs.contains(&pc) => {
                    let matches = self.collect_matches(pc, default_space, false);
                    let dispatch = match self.dispatch_matches(emu, pc, &matches) {
                        Ok(outcome) => outcome,
                        Err(err) => {
                            if emu.pc() == pc {
                                emu.set_pc(Address::new(pc.space, pc.offset.wrapping_add(1)));
                                emu.set_pc(pc);
                            }
                            return Err(err);
                        }
                    };
                    self.mem_modified |= dispatch.mem_modified;
                    apply_mem_invalidation(emu, jit.as_deref_mut(), &dispatch)?;
                    match dispatch.action {
                        HookAction::Stop => {
                            let hook = dispatch.stopped_by.unwrap_or(HookId(0));
                            return Ok(HookRunOutcome::StoppedByHook { hook, addr: pc });
                        }
                        HookAction::Skip => {
                            if !dispatch.pc_redirected
                                && let Err(decode_exit) = skip_instruction(emu, pc)
                            {
                                return Ok(HookRunOutcome::Completed(decode_exit));
                            }
                            if !dispatch.pc_redirected || executed == 0 {
                                remaining = remaining.saturating_sub(1);
                            }
                        }
                        HookAction::Continue => {
                            if dispatch.pc_redirected {
                                if executed == 0 {
                                    remaining = remaining.saturating_sub(1);
                                }
                            } else if bps.user_bps.contains(&pc) {
                                return Ok(HookRunOutcome::Completed(EmuExit::Breakpoint(pc)));
                            }
                        }
                    }
                }
                other => return Ok(HookRunOutcome::Completed(other)),
            }
        }
        Ok(HookRunOutcome::Completed(EmuExit::StepLimit))
    }

    fn run_stepped(
        &mut self,
        emu: &mut Emulator,
        mut jit: Option<&mut JitEngine>,
        max_insns: u64,
    ) -> Result<HookRunOutcome, LuaError> {
        let default_space = emu.isa_info().default_space;
        let const_space = emu.isa_info().const_space;
        let mut remaining = max_insns;
        let mut expected_next_pc: Option<Address> = None;
        while remaining > 0 {
            let pc = emu.pc();
            let is_block_entry = expected_next_pc.is_none_or(|exp| exp != pc);
            let matches = self.collect_matches(pc, default_space, is_block_entry);
            if !matches.is_empty() {
                let dispatch = self.dispatch_matches(emu, pc, &matches)?;
                self.mem_modified |= dispatch.mem_modified;
                apply_mem_invalidation(emu, jit.as_deref_mut(), &dispatch)?;
                match dispatch.action {
                    HookAction::Stop => {
                        let hook = dispatch.stopped_by.unwrap_or(HookId(0));
                        return Ok(HookRunOutcome::StoppedByHook { hook, addr: pc });
                    }
                    HookAction::Skip => {
                        if !dispatch.pc_redirected
                            && let Err(decode_exit) = skip_instruction(emu, pc)
                        {
                            return Ok(HookRunOutcome::Completed(decode_exit));
                        }
                        expected_next_pc = None;
                        remaining = remaining.saturating_sub(1);
                        continue;
                    }
                    HookAction::Continue => {
                        if dispatch.pc_redirected {
                            expected_next_pc = None;
                            remaining = remaining.saturating_sub(1);
                            continue;
                        }
                    }
                }
            }
            let decoded = match emu.decode_at(pc, emu.context()) {
                Ok(inst) => inst,
                Err(exit) => return Ok(HookRunOutcome::Completed(exit)),
            };
            let span = u64::from(decoded.len).saturating_add(u64::from(decoded.delay_slot_bytes));
            let fallthrough = Address::new(pc.space, pc.offset.wrapping_add(span));
            let ends_block = inst_ends_block(&decoded, const_space);
            match emu.step_insn() {
                EmuExit::StepLimit => {
                    remaining = remaining.saturating_sub(1);
                    if ends_block || emu.pc() != fallthrough {
                        expected_next_pc = None;
                    } else {
                        expected_next_pc = Some(fallthrough);
                    }
                }
                other => return Ok(HookRunOutcome::Completed(other)),
            }
        }
        Ok(HookRunOutcome::Completed(EmuExit::StepLimit))
    }

    fn collect_matches(
        &self,
        pc: Address,
        default_space: AddressSpaceId,
        is_block_entry: bool,
    ) -> Vec<HookMatch> {
        let mut out = Vec::new();
        for (&id, entry) in &self.hooks {
            if !entry.enabled {
                continue;
            }
            let matched = match entry.kind {
                HookKind::Address { addr } => pc.space == default_space && addr == pc.offset,
                HookKind::Range {
                    start,
                    end_exclusive,
                } => pc.space == default_space && start <= pc.offset && pc.offset < end_exclusive,
                HookKind::Block => is_block_entry,
            };
            if matched {
                out.push(HookMatch {
                    id,
                    slot: entry.slot.clone(),
                });
            }
        }
        out
    }

    fn dispatch_matches(
        &mut self,
        emu: &mut Emulator,
        pc: Address,
        matches: &[HookMatch],
    ) -> Result<HookDispatchOutcome, LuaError> {
        let mut mem_modified = false;
        let mut requires_full_flush = false;
        let mut written_ranges = Vec::new();
        for item in matches {
            let req = EmuCallRequest {
                slot: &item.slot,
                pc,
                args: &[],
                arg_values: &[],
                arg_varnodes: &[],
                extra_lua_args: vec![LuaValue::Int(u64_to_lua_int(pc.offset))],
            };
            let result = self
                .engine
                .call_with_emulator(req, emu, &mut self.snapshots)?;
            mem_modified |= result.exit.mem_modified;
            requires_full_flush |= result.exit.requires_full_flush;
            if !requires_full_flush {
                written_ranges.extend(result.exit.written_ranges);
            }
            let action = parse_hook_action(&result.value)?;
            match action {
                HookAction::Stop => {
                    return Ok(HookDispatchOutcome {
                        action: HookAction::Stop,
                        stopped_by: Some(item.id),
                        pc_redirected: result.exit.pc_changed,
                        mem_modified,
                        requires_full_flush,
                        written_ranges,
                    });
                }
                HookAction::Skip => {
                    return Ok(HookDispatchOutcome {
                        action: HookAction::Skip,
                        stopped_by: None,
                        pc_redirected: result.exit.pc_changed,
                        mem_modified,
                        requires_full_flush,
                        written_ranges,
                    });
                }
                HookAction::Continue => {
                    if result.exit.pc_changed {
                        return Ok(HookDispatchOutcome {
                            action: HookAction::Continue,
                            stopped_by: None,
                            pc_redirected: true,
                            mem_modified,
                            requires_full_flush,
                            written_ranges,
                        });
                    }
                }
            }
        }
        Ok(HookDispatchOutcome {
            action: HookAction::Continue,
            stopped_by: None,
            pc_redirected: false,
            mem_modified,
            requires_full_flush,
            written_ranges,
        })
    }
}

fn apply_mem_invalidation(
    emu: &mut Emulator,
    jit: Option<&mut JitEngine>,
    dispatch: &HookDispatchOutcome,
) -> Result<(), LuaError> {
    if !dispatch.mem_modified {
        return Ok(());
    }
    emu.clear_decode_cache();
    let Some(engine) = jit else {
        return Ok(());
    };
    let smc = emu.drain_smc_events();
    if dispatch.requires_full_flush || emu.mmu().paging_enabled() {
        let _flushed = engine
            .flush()
            .map_err(|err| LuaError::Runtime(format!("JIT flush failed: {err}")))?;
        return Ok(());
    }
    for range in smc {
        let len = range.end.saturating_sub(range.start);
        let _inv = engine
            .invalidate_range(range.start, len)
            .map_err(|err| LuaError::Runtime(format!("JIT invalidation failed: {err}")))?;
    }
    for wr in &dispatch.written_ranges {
        let _inv = engine
            .invalidate_range(wr.start, wr.len)
            .map_err(|err| LuaError::Runtime(format!("JIT invalidation failed: {err}")))?;
    }
    Ok(())
}

fn parse_hook_action(value: &LuaValue) -> Result<HookAction, LuaError> {
    if let Some(decoded) = decode_action_table(value) {
        return decoded;
    }
    match value {
        LuaValue::Nil | LuaValue::Bool(true) => Ok(HookAction::Continue),
        LuaValue::Bool(false) => Ok(HookAction::Stop),
        LuaValue::Bytes(bytes) if bytes.as_slice() == CONTINUE_SENTINEL.as_bytes() => {
            Ok(HookAction::Continue)
        }
        LuaValue::Bytes(bytes) if bytes.as_slice() == STOP_SENTINEL.as_bytes() => {
            Ok(HookAction::Stop)
        }
        LuaValue::Bytes(bytes) if bytes.as_slice() == SKIP_SENTINEL.as_bytes() => {
            Ok(HookAction::Skip)
        }
        other => Err(LuaError::Runtime(format!(
            "Lua hook returned unsupported action type {}",
            other.type_name()
        ))),
    }
}

fn skip_instruction(emu: &mut Emulator, pc: Address) -> Result<(), EmuExit> {
    let decoded = emu.decode_at(pc, emu.context())?;
    let span = u64::from(decoded.len).saturating_add(u64::from(decoded.delay_slot_bytes));
    emu.set_pc(Address::new(pc.space, pc.offset.wrapping_add(span)));
    Ok(())
}

fn inst_ends_block(decoded: &DecodedInst, const_space: AddressSpaceId) -> bool {
    decoded.ops.iter().any(|inst| match inst.op {
        PcodeOp::Branch | PcodeOp::CBranch => inst
            .inputs
            .first()
            .is_some_and(|target| target.space != const_space),
        PcodeOp::BranchInd | PcodeOp::Call | PcodeOp::CallInd | PcodeOp::Return => true,
        _ => false,
    })
}

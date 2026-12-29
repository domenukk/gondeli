// SPDX-License-Identifier: MIT OR Apache-2.0
//! Sandboxed `LuaEngine` runtime, configuration, error taxonomy, and execution telemetry.

use core::fmt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

use cit_lua::{
    ExecutionMode, FromLua, FromLuaMulti, IntoLua, IntoLuaMulti, JitMutatorError, Lua, LuaChunkId,
    LuaConfig as CitLuaConfig, LuaFunctionRef, LuaHostCall, LuaIoPolicy, LuaMultiValue,
    LuaPrintMode, LuaValue,
};
use gndli_core::{Address, FastMap, Varnode, new_fast_map};
use gndli_emu::{CpuState, Emulator, SoftMmu, Value};
use gndli_sleigh::IsaInfo;
use serde::{Deserialize, Serialize};

use crate::bridge::{BridgeCallResult, BridgeEnterParams, SharedEmuBridge, SnapshotStore};
use crate::runtime_sandbox::{
    PrivateDispatch, bootstrap_sandbox_and_dispatch, install_emu_into_dispatch,
    reject_forbidden_namespaces, validate_scoped_dir,
};

/// Default deterministic instruction/backedge fuel cap per Lua invocation.
pub const DEFAULT_MAX_FUEL: u64 = 1_000_000;

/// Default cumulative VM arena memory budget in bytes (`16 MiB`).
pub const DEFAULT_MAX_MEMORY_BYTES: usize = 16 * 1024 * 1024;

/// Default cap on captured `print(...)` output bytes (`64 KiB`).
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 64 * 1024;

/// Fixed SplitMix64 seed used when [`LuaConfig::deterministic`] is `true`.
pub const DEFAULT_DETERMINISTIC_SEED: u64 = 0x474e_444c_495f_4c55;

pub(crate) const MAX_STRING_BYTES_CAP: usize = 64 * 1024 * 1024;
const MIN_ARENA_ITEMS: usize = 256;
const MAX_ARENA_ITEMS: usize = 1_048_576;
const MIN_OUTPUT_BYTES: usize = 256;
const BYTES_PER_ARENA_ITEM_ESTIMATE: usize = 64;
const DEFAULT_JIT_THRESHOLD: u32 = 4;

static NONDET_SEED_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Filesystem and `require` isolation policy for a [`LuaEngine`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum LuaIoMode {
    /// Strict hermetic sandbox: `io`, `os`, `package`, `require`, `loadfile`, `dofile`, `load`,
    /// and `coroutine` remain absent (default).
    #[default]
    Sandboxed,
    /// Pure in-memory virtual filesystem exposing `io.*`, `loadfile`, `dofile`, `os.remove`,
    /// `os.rename`, `os.tmpname`, and `coroutine` with zero host disk access.
    Memory,
    /// Host filesystem and `require(...)` strictly confined inside an existing non-symlink
    /// directory (`io.*`, `loadfile`, `dofile`, `os.remove`, `os.rename`, `os.tmpname`, and
    /// `coroutine`). Rejected on `wasm32`.
    ScopedDir(PathBuf),
}

/// Configuration for a sandboxed [`LuaEngine`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LuaConfig {
    /// Maximum instruction/backedge fuel allowed per invocation (must be `> 0`; saturated to
    /// `u32::MAX` for the underlying `cit-lua` counter).
    pub max_fuel: u64,
    /// Maximum cumulative VM arena memory budget in bytes (must be `> 0`).
    pub max_memory_bytes: usize,
    /// Whether to JIT-compile hot Lua functions (after the default invocation threshold) when
    /// the `jit` Cargo feature is enabled.
    ///
    /// When `false`, `jit_threshold` is set to `u32::MAX` so loopless functions remain on
    /// `cit-lua`'s Tier-0 interpreter. Disable the `jit` Cargo feature to run all chunks
    /// (including loops) through the pure portable IR interpreter.
    pub enable_jit: bool,
    /// Whether to enforce strictly deterministic execution (fixed PRNG seed, no host clocks).
    pub deterministic: bool,
    /// Filesystem and `require` isolation policy (defaults to [`LuaIoMode::Sandboxed`]).
    #[serde(default)]
    pub io_mode: LuaIoMode,
}

impl Default for LuaConfig {
    fn default() -> Self {
        Self {
            max_fuel: DEFAULT_MAX_FUEL,
            max_memory_bytes: DEFAULT_MAX_MEMORY_BYTES,
            enable_jit: true,
            deterministic: true,
            io_mode: LuaIoMode::Sandboxed,
        }
    }
}

impl LuaConfig {
    /// Validate that all configured limits are strictly positive and any scoped directory exists
    /// and is free of untrusted symlinks.
    pub fn validate(&self) -> Result<(), LuaError> {
        if self.max_fuel == 0 {
            return Err(LuaError::InvalidConfig("max_fuel must be > 0".to_string()));
        }
        if self.max_memory_bytes == 0 {
            return Err(LuaError::InvalidConfig(
                "max_memory_bytes must be > 0".to_string(),
            ));
        }
        if let LuaIoMode::ScopedDir(ref dir) = self.io_mode {
            let _resolved = validate_scoped_dir(dir)?;
        }
        Ok(())
    }

    pub(crate) fn to_cit_config(&self) -> Result<CitLuaConfig, LuaError> {
        if self.max_fuel == 0 {
            return Err(LuaError::InvalidConfig("max_fuel must be > 0".to_string()));
        }
        if self.max_memory_bytes == 0 {
            return Err(LuaError::InvalidConfig(
                "max_memory_bytes must be > 0".to_string(),
            ));
        }
        let fuel = u32::try_from(self.max_fuel).unwrap_or(u32::MAX);
        let max_string_bytes = self.max_memory_bytes.min(MAX_STRING_BYTES_CAP);
        let max_arena_items = (self.max_memory_bytes / BYTES_PER_ARENA_ITEM_ESTIMATE)
            .clamp(MIN_ARENA_ITEMS, MAX_ARENA_ITEMS);
        let max_output_bytes = self
            .max_memory_bytes
            .clamp(MIN_OUTPUT_BYTES, DEFAULT_MAX_OUTPUT_BYTES);
        let jit_threshold = if self.enable_jit {
            DEFAULT_JIT_THRESHOLD
        } else {
            u32::MAX
        };
        let seed = if self.deterministic {
            DEFAULT_DETERMINISTIC_SEED
        } else {
            next_mixed_seed()
        };
        let base = CitLuaConfig::default()
            .with_fuel(fuel)
            .with_max_total_bytes(self.max_memory_bytes)
            .with_max_string_bytes(max_string_bytes)
            .with_max_arena_items(max_arena_items)
            .with_max_output_bytes(max_output_bytes)
            .with_print_mode(LuaPrintMode::Capture)
            .with_jit_threshold(jit_threshold)
            .with_seed(seed);
        match &self.io_mode {
            LuaIoMode::Sandboxed => Ok(base
                .with_strict_sandbox(true)
                .with_io_policy(LuaIoPolicy::Sandboxed)),
            LuaIoMode::Memory => Ok(base
                .with_strict_sandbox(false)
                .with_io_policy(LuaIoPolicy::Memory)),
            LuaIoMode::ScopedDir(dir) => {
                let resolved = validate_scoped_dir(dir)?;
                Ok(base
                    .with_strict_sandbox(false)
                    .with_io_policy(LuaIoPolicy::ScopedDir(resolved.clone()))
                    .with_module_dir(&resolved))
            }
        }
    }
}

fn next_mixed_seed() -> u64 {
    let seq = NONDET_SEED_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut z = seq
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(DEFAULT_DETERMINISTIC_SEED);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Bit-preserving conversion from unsigned `u64` to Lua 5.4 signed 64-bit integer.
#[inline]
#[must_use]
pub const fn u64_to_lua_int(value: u64) -> i64 {
    i64::from_ne_bytes(value.to_ne_bytes())
}

/// Bit-preserving conversion from Lua 5.4 signed 64-bit integer to unsigned `u64`.
#[inline]
#[must_use]
pub const fn lua_int_to_u64(value: i64) -> u64 {
    u64::from_ne_bytes(value.to_ne_bytes())
}

/// Typed error taxonomy returned by [`LuaEngine`] and its extension adapters.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum LuaError {
    /// Invalid engine, handler, hook, peripheral, or transform configuration.
    #[error("invalid Lua configuration: {0}")]
    InvalidConfig(String),
    /// Lua source failed parsing or identifier validation.
    #[error("Lua syntax error: {0}")]
    Syntax(String),
    /// Native or WebAssembly JIT compilation failed or encountered an unsupported construct.
    #[error("Lua compilation error: {0}")]
    Compile(String),
    /// Lua invocation exceeded its deterministic per-call fuel budget.
    #[error("Lua fuel exhausted after {limit} unit(s)")]
    FuelExhausted {
        /// Configured fuel budget for the invocation.
        limit: u64,
    },
    /// Lua invocation exceeded its configured arena memory limit.
    #[error("Lua memory limit exceeded: {0}")]
    MemoryExhausted(String),
    /// Lua runtime error (including script `error(...)`, host callback errors, or type mismatch).
    #[error("Lua runtime error: {0}")]
    Runtime(String),
    /// Script produced more output bytes than the configured ceiling.
    #[error("Lua output size {actual} exceeds limit of {limit} byte(s)")]
    OutputTooLarge {
        /// Actual byte length produced by the script.
        actual: usize,
        /// Configured upper bound in bytes.
        limit: usize,
    },
    /// Requested module, handler, or global Lua function does not exist.
    #[error("Lua symbol not found: {0}")]
    NotFound(String),
    /// Internal synchronization lock was poisoned by a prior panic.
    #[error("Lua engine state poisoned: {0}")]
    Poisoned(String),
}

pub(crate) fn map_cit_error(err: JitMutatorError) -> LuaError {
    match err {
        JitMutatorError::Timeout { max_fuel } => LuaError::FuelExhausted {
            limit: u64::from(max_fuel),
        },
        JitMutatorError::SyntaxError(msg) => LuaError::Syntax(msg),
        JitMutatorError::CodegenError(msg) | JitMutatorError::UnsupportedConstruct(msg) => {
            LuaError::Compile(msg)
        }
        JitMutatorError::RuntimeError(msg) => {
            let lower = msg.to_ascii_lowercase();
            if lower.contains("not enough memory")
                || lower.contains("memory limit")
                || lower.contains("max_total_bytes")
                || lower.contains("arena")
            {
                LuaError::MemoryExhausted(msg)
            } else {
                LuaError::Runtime(msg)
            }
        }
    }
}

/// Cumulative execution counters exposed by [`LuaEngine::telemetry`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LuaTelemetry {
    /// Total number of Lua chunk, expression, or function invocations attempted.
    pub calls: u64,
    /// Cumulative instruction/backedge fuel consumed across all invocations.
    pub fuel_used: u64,
    /// Total number of invocations that terminated with an error.
    pub errors: u64,
}

/// Opaque handle to a compiled module cached inside a [`LuaEngine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LuaModuleId {
    chunk: LuaChunkId,
    generation: u64,
}

struct CachedModule {
    id: LuaModuleId,
    source: String,
}

/// Generation-tagged handle to a private compiled handler slot inside a [`LuaEngine`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct HandlerSlot {
    pub(crate) key: String,
    pub(crate) generation: u64,
}

pub(crate) struct EngineVm {
    pub(crate) lua: Lua,
    modules: FastMap<String, CachedModule>,
    generation: u64,
    next_slot: u64,
    dispatch: PrivateDispatch,
}

impl EngineVm {
    fn new(
        cit_cfg: CitLuaConfig,
        io_mode: &LuaIoMode,
        deterministic: bool,
    ) -> Result<Self, LuaError> {
        let mut lua = Lua::with_config(cit_cfg);
        let dispatch = bootstrap_sandbox_and_dispatch(&mut lua, io_mode, deterministic)?;
        Ok(Self {
            lua,
            modules: new_fast_map(),
            generation: 1,
            next_slot: 1,
            dispatch,
        })
    }

    pub(crate) fn alloc_slot_key(&mut self, prefix: &str) -> String {
        let id = self.next_slot;
        self.next_slot = self.next_slot.wrapping_add(1);
        format!("{prefix}_{id}")
    }
}

/// Parameters for invoking a compiled handler slot against a live emulator bridge.
pub(crate) struct EmuCallRequest<'a> {
    pub(crate) slot: &'a HandlerSlot,
    pub(crate) pc: Address,
    pub(crate) args: &'a [u64],
    pub(crate) arg_values: &'a [Value],
    pub(crate) arg_varnodes: &'a [Varnode],
    pub(crate) extra_lua_args: Vec<LuaValue>,
}

/// Thread-safe, strictly sandboxed Lua 5.4 engine with module caching and telemetry.
pub struct LuaEngine {
    config: LuaConfig,
    vm: Mutex<EngineVm>,
    emu_bridge: OnceLock<SharedEmuBridge>,
    calls: AtomicU64,
    fuel_used: AtomicU64,
    errors: AtomicU64,
    last_error: Mutex<Option<LuaError>>,
}

impl fmt::Debug for LuaEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LuaEngine")
            .field("config", &self.config)
            .field("telemetry", &self.telemetry())
            .field("has_emu_bridge", &self.emu_bridge.get().is_some())
            .finish()
    }
}

impl LuaEngine {
    /// Construct a new sandboxed [`LuaEngine`] with explicit [`LuaConfig`].
    pub fn new(config: LuaConfig) -> Result<Self, LuaError> {
        let cit_cfg = config.to_cit_config()?;
        let vm = EngineVm::new(cit_cfg, &config.io_mode, config.deterministic)?;
        Ok(Self {
            config,
            vm: Mutex::new(vm),
            emu_bridge: OnceLock::new(),
            calls: AtomicU64::new(0),
            fuel_used: AtomicU64::new(0),
            errors: AtomicU64::new(0),
            last_error: Mutex::new(None),
        })
    }

    /// Construct a new sandboxed [`LuaEngine`] using [`LuaConfig::default`].
    pub fn with_defaults() -> Result<Self, LuaError> {
        Self::new(LuaConfig::default())
    }

    /// Return the immutable [`LuaConfig`] backing this engine.
    #[must_use]
    pub const fn config(&self) -> &LuaConfig {
        &self.config
    }

    /// Snapshot the engine's cumulative execution telemetry counters.
    #[must_use]
    pub fn telemetry(&self) -> LuaTelemetry {
        LuaTelemetry {
            calls: self.calls.load(Ordering::Relaxed),
            fuel_used: self.fuel_used.load(Ordering::Relaxed),
            errors: self.errors.load(Ordering::Relaxed),
        }
    }

    /// Return a clone of the most recent [`LuaError`] recorded by this engine, if any.
    pub fn last_error(&self) -> Result<Option<LuaError>, LuaError> {
        let guard = self
            .last_error
            .lock()
            .map_err(|err| LuaError::Poisoned(err.to_string()))?;
        Ok(guard.clone())
    }

    /// Take and clear the most recent [`LuaError`] recorded by this engine, if any.
    pub fn take_last_error(&self) -> Result<Option<LuaError>, LuaError> {
        let mut guard = self
            .last_error
            .lock()
            .map_err(|err| LuaError::Poisoned(err.to_string()))?;
        Ok(guard.take())
    }

    /// Clear any recorded last error on this engine.
    pub fn clear_last_error(&self) -> Result<(), LuaError> {
        let mut guard = self
            .last_error
            .lock()
            .map_err(|err| LuaError::Poisoned(err.to_string()))?;
        *guard = None;
        Ok(())
    }

    fn record_error(&self, err: &LuaError) {
        let mut guard = match self.last_error.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = Some(err.clone());
    }

    /// Return the active `cit-lua` execution mode (`NativeJit`, `WasmJit`, or `Interpreter`).
    pub fn execution_mode(&self) -> Result<ExecutionMode, LuaError> {
        let guard = self.lock_vm()?;
        Ok(guard.lua.execution_mode())
    }

    /// Return the number of live compiled JIT code slots held by the underlying VM.
    pub fn compiled_code_slots(&self) -> Result<usize, LuaError> {
        let guard = self.lock_vm()?;
        Ok(guard.lua.compiled_code_slots())
    }

    /// Return the approximate live VM arena memory usage in bytes.
    pub fn memory_used_bytes(&self) -> Result<usize, LuaError> {
        let guard = self.lock_vm()?;
        Ok(guard.lua.memory_used_bytes())
    }

    /// Drain and return all captured `print(...)` output from the sandboxed VM.
    pub fn take_output(&self) -> Result<String, LuaError> {
        let mut guard = self.lock_vm()?;
        Ok(guard.lua.take_output())
    }

    /// Compile and execute a Lua 5.4 chunk inside the sandboxed VM.
    pub fn exec(&self, chunk: &str) -> Result<(), LuaError> {
        if let Err(err) = reject_forbidden_namespaces(chunk) {
            return self.record_outcome(0, Err(err));
        }
        let mut guard = self.lock_vm()?;
        let res = guard.lua.exec(chunk).map_err(map_cit_error);
        let used = guard.lua.last_fuel_used();
        self.record_outcome(used, res)
    }

    /// Compile and evaluate a Lua 5.4 expression or chunk, returning [`LuaValue`].
    pub fn eval(&self, chunk_or_expr: &str) -> Result<LuaValue, LuaError> {
        self.eval_as(chunk_or_expr)
    }

    /// Compile and evaluate a Lua 5.4 expression or chunk, converting the result to `R`.
    pub fn eval_as<R: FromLuaMulti>(&self, chunk_or_expr: &str) -> Result<R, LuaError> {
        if let Err(err) = reject_forbidden_namespaces(chunk_or_expr) {
            return self.record_outcome(0, Err(err));
        }
        let mut guard = self.lock_vm()?;
        let res = guard.lua.eval::<R>(chunk_or_expr).map_err(map_cit_error);
        let used = guard.lua.last_fuel_used();
        self.record_outcome(used, res)
    }

    /// Compile and cache a named Lua module chunk for reuse across invocations.
    ///
    /// If `name` was already loaded with identical `source`, the existing [`LuaModuleId`] is
    /// returned without recompiling.
    pub fn load_module(&self, name: &str, source: &str) -> Result<LuaModuleId, LuaError> {
        if name.trim().is_empty() {
            return Err(LuaError::InvalidConfig(
                "module name must not be empty".to_string(),
            ));
        }
        if let Err(err) = reject_forbidden_namespaces(source) {
            return self.record_outcome(0, Err(err));
        }
        let mut guard = self.lock_vm()?;
        if let Some(existing) = guard.modules.get(name)
            && existing.source == source
        {
            return Ok(existing.id);
        }
        let chunk = match guard.lua.load_chunk(source) {
            Ok(id) => id,
            Err(err) => {
                let mapped = map_cit_error(err);
                return self.record_outcome(0, Err(mapped));
            }
        };
        let id = LuaModuleId {
            chunk,
            generation: guard.generation,
        };
        let _prev = guard.modules.insert(
            name.to_string(),
            CachedModule {
                id,
                source: source.to_string(),
            },
        );
        Ok(id)
    }

    /// Return `true` if a compiled module with `name` is currently cached.
    pub fn has_module(&self, name: &str) -> Result<bool, LuaError> {
        let guard = self.lock_vm()?;
        Ok(guard.modules.contains_key(name))
    }

    /// Invoke a previously compiled [`LuaModuleId`], returning [`LuaValue`].
    pub fn call_module(
        &self,
        module: LuaModuleId,
        args: impl IntoLuaMulti,
    ) -> Result<LuaValue, LuaError> {
        self.call_module_as(module, args)
    }

    /// Invoke a previously compiled [`LuaModuleId`], converting the return value to `R`.
    pub fn call_module_as<R: FromLuaMulti>(
        &self,
        module: LuaModuleId,
        args: impl IntoLuaMulti,
    ) -> Result<R, LuaError> {
        let mut guard = self.lock_vm()?;
        if module.generation != guard.generation {
            let err = LuaError::NotFound("module handle invalidated by engine reset".to_string());
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.errors.fetch_add(1, Ordering::Relaxed);
            self.record_error(&err);
            return Err(err);
        }
        let res = guard
            .lua
            .call_chunk::<R>(module.chunk, args)
            .map_err(map_cit_error);
        let used = guard.lua.last_fuel_used();
        self.record_outcome(used, res)
    }

    /// Call a global or dotted-path Lua function, returning [`LuaValue`].
    pub fn call(&self, func_path: &str, args: impl IntoLuaMulti) -> Result<LuaValue, LuaError> {
        self.call_as(func_path, args)
    }

    /// Call a global or dotted-path Lua function, converting the return value to `R`.
    pub fn call_as<R: FromLuaMulti>(
        &self,
        func_path: &str,
        args: impl IntoLuaMulti,
    ) -> Result<R, LuaError> {
        let mut guard = self.lock_vm()?;
        let res = guard.lua.call::<R>(func_path, args).map_err(map_cit_error);
        let used = guard.lua.last_fuel_used();
        self.record_outcome(used, res)
    }

    /// Return `true` if `func_path` resolves to a callable Lua function in this engine.
    pub fn has_function(&self, func_path: &str) -> Result<bool, LuaError> {
        let guard = self.lock_vm()?;
        Ok(guard.lua.has_function(func_path))
    }

    /// Set a global variable inside the sandboxed Lua VM.
    pub fn set_global(&self, name: &str, value: impl IntoLua) -> Result<(), LuaError> {
        let mut guard = self.lock_vm()?;
        guard.lua.set(name, value).map_err(map_cit_error)
    }

    /// Read and convert a global variable from the sandboxed Lua VM.
    pub fn get_global<T: FromLua>(&self, name: &str) -> Result<T, LuaError> {
        let guard = self.lock_vm()?;
        guard.lua.get::<T>(name).map_err(map_cit_error)
    }

    /// Register a raw global host function callable from Lua.
    pub fn register_raw_fn<F>(&self, name: &str, func: F) -> Result<(), LuaError>
    where
        F: Fn(&mut LuaHostCall<'_>, &[LuaValue]) -> Result<Vec<LuaValue>, String>
            + Send
            + Sync
            + 'static,
    {
        let mut guard = self.lock_vm()?;
        let _vm = guard
            .lua
            .register_raw_fn(name, func)
            .map_err(map_cit_error)?;
        Ok(())
    }

    /// Register a raw module-namespaced host function `module.name(...)` callable from Lua.
    pub fn register_module_raw_fn<F>(
        &self,
        module: &str,
        name: &str,
        func: F,
    ) -> Result<(), LuaError>
    where
        F: Fn(&mut LuaHostCall<'_>, &[LuaValue]) -> Result<Vec<LuaValue>, String>
            + Send
            + Sync
            + 'static,
    {
        let mut guard = self.lock_vm()?;
        let _vm = guard
            .lua
            .register_raw_module_fn(module, name, func)
            .map_err(map_cit_error)?;
        Ok(())
    }

    /// Reset all Lua globals, compiled code, and cached modules while preserving registered host
    /// callbacks and [`LuaConfig`].
    pub fn reset(&self) -> Result<(), LuaError> {
        let mut guard = self.lock_vm()?;
        guard.lua.reset();
        guard.modules.clear();
        let next_gen = guard.generation.wrapping_add(1);
        guard.generation = if next_gen == 0 { 1 } else { next_gen };
        let dispatch = bootstrap_sandbox_and_dispatch(
            &mut guard.lua,
            &self.config.io_mode,
            self.config.deterministic,
        )?;
        if self.emu_bridge.get().is_some() {
            install_emu_into_dispatch(&mut guard.lua, &dispatch)?;
        }
        guard.dispatch = dispatch;
        drop(guard);
        self.clear_last_error()?;
        Ok(())
    }

    pub(crate) fn ensure_emu_bridge(&self) -> Result<&SharedEmuBridge, LuaError> {
        if let Some(existing) = self.emu_bridge.get() {
            return Ok(existing);
        }
        let mut guard = self.lock_vm()?;
        if let Some(existing) = self.emu_bridge.get() {
            return Ok(existing);
        }
        let bridge = SharedEmuBridge::install(&mut guard.lua, self.config.max_memory_bytes)?;
        let vm = &mut *guard;
        install_emu_into_dispatch(&mut vm.lua, &vm.dispatch)?;
        if let Err(_race) = self.emu_bridge.set(bridge) {
            // Another initializer raced ahead before our lock; return the installed instance.
        }
        self.emu_bridge.get().ok_or_else(|| {
            LuaError::Poisoned("failed to initialize shared emulator bridge".to_string())
        })
    }

    pub(crate) fn compile_handler_slot(
        &self,
        prefix: &str,
        source: &str,
    ) -> Result<HandlerSlot, LuaError> {
        if source.trim().is_empty() {
            return Err(LuaError::InvalidConfig(
                "Lua handler script must not be empty".to_string(),
            ));
        }
        if let Err(err) = reject_forbidden_namespaces(source) {
            return self.record_outcome(0, Err(err));
        }
        let mut guard = self.lock_vm()?;
        let slot_key = guard.alloc_slot_key(prefix);
        let generation = guard.generation;
        let compile_fn = guard.dispatch.compile_slot;
        let args = LuaMultiValue(vec![
            LuaValue::Bytes(slot_key.as_bytes().to_vec()),
            LuaValue::Bytes(source.as_bytes().to_vec()),
        ]);
        let raw_res = compile_fn
            .call::<LuaValue>(&mut guard.lua, args)
            .map_err(map_cit_error);
        let used = guard.lua.last_fuel_used();
        let res = match raw_res {
            Ok(LuaValue::Nil) => Ok(HandlerSlot {
                key: slot_key,
                generation,
            }),
            Ok(LuaValue::Bytes(msg)) => {
                Err(LuaError::Syntax(String::from_utf8_lossy(&msg).into_owned()))
            }
            Ok(other) => Err(LuaError::Runtime(format!(
                "unexpected handler compiler response type {}",
                other.type_name()
            ))),
            Err(err) => Err(err),
        };
        self.record_outcome(used, res)
    }

    pub(crate) fn remove_handler_slot(&self, slot: &HandlerSlot) -> Result<(), LuaError> {
        let mut guard = self.lock_vm()?;
        if guard.generation != slot.generation {
            return Ok(());
        }
        let remove_fn = guard.dispatch.remove_slot;
        remove_fn
            .call::<()>(&mut guard.lua, slot.key.as_str())
            .map_err(map_cit_error)
    }

    /// Pre-validate handler sources inside an isolated scratch engine before mutating live state.
    pub(crate) fn validate_handler_sources(
        &self,
        prefix: &str,
        sources: &[&str],
    ) -> Result<(), LuaError> {
        if sources.is_empty() {
            return Ok(());
        }
        for &src in sources {
            if src.trim().is_empty() {
                return Err(LuaError::InvalidConfig(
                    "Lua handler script must not be empty".to_string(),
                ));
            }
            reject_forbidden_namespaces(src)?;
        }
        let scratch_cfg = LuaConfig {
            enable_jit: false,
            io_mode: LuaIoMode::Sandboxed,
            ..self.config.clone()
        };
        let scratch = Self::new(scratch_cfg)?;
        let _bridge = scratch.ensure_emu_bridge()?;
        for &src in sources {
            let _slot = scratch.compile_handler_slot(prefix, src)?;
        }
        Ok(())
    }

    pub(crate) fn call_with_parts(
        &self,
        req: EmuCallRequest<'_>,
        cpu: &mut CpuState,
        mmu: &mut SoftMmu,
        isa: &IsaInfo,
        snapshots: &mut SnapshotStore,
    ) -> Result<BridgeCallResult, LuaError> {
        let bridge = self.ensure_emu_bridge()?;
        let mut vm_guard = self.lock_vm()?;
        if req.slot.generation != vm_guard.generation {
            return self.record_outcome(
                0,
                Err(LuaError::NotFound(
                    "Lua handler invalidated by engine reset".to_string(),
                )),
            );
        }
        let bridge_guard = bridge.enter_parts(
            cpu,
            mmu,
            isa,
            snapshots,
            BridgeEnterParams {
                pc: req.pc,
                args: req.args,
                arg_values: req.arg_values,
                arg_varnodes: req.arg_varnodes,
            },
        )?;
        let invoke_fn = vm_guard.dispatch.invoke_slot;
        let res = invoke_slot_locked(
            &mut vm_guard.lua,
            invoke_fn,
            &req.slot.key,
            req.extra_lua_args,
        );
        let used = vm_guard.lua.last_fuel_used();
        let exit = bridge_guard.finish();
        let value = self.record_outcome(used, res)?;
        Ok(BridgeCallResult { value, exit })
    }

    pub(crate) fn call_with_emulator(
        &self,
        req: EmuCallRequest<'_>,
        emu: &mut Emulator,
        snapshots: &mut SnapshotStore,
    ) -> Result<BridgeCallResult, LuaError> {
        let bridge = self.ensure_emu_bridge()?;
        let mut vm_guard = self.lock_vm()?;
        if req.slot.generation != vm_guard.generation {
            return self.record_outcome(
                0,
                Err(LuaError::NotFound(
                    "Lua handler invalidated by engine reset".to_string(),
                )),
            );
        }
        let bridge_guard = bridge.enter_emulator(
            emu,
            snapshots,
            BridgeEnterParams {
                pc: req.pc,
                args: req.args,
                arg_values: req.arg_values,
                arg_varnodes: req.arg_varnodes,
            },
        )?;
        let invoke_fn = vm_guard.dispatch.invoke_slot;
        let res = invoke_slot_locked(
            &mut vm_guard.lua,
            invoke_fn,
            &req.slot.key,
            req.extra_lua_args,
        );
        let used = vm_guard.lua.last_fuel_used();
        let exit = bridge_guard.finish();
        let value = self.record_outcome(used, res)?;
        Ok(BridgeCallResult { value, exit })
    }

    pub(crate) fn lock_vm(&self) -> Result<MutexGuard<'_, EngineVm>, LuaError> {
        self.vm
            .lock()
            .map_err(|err| LuaError::Poisoned(err.to_string()))
    }

    pub(crate) fn record_outcome<T>(
        &self,
        fuel_used: u32,
        res: Result<T, LuaError>,
    ) -> Result<T, LuaError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.fuel_used
            .fetch_add(u64::from(fuel_used), Ordering::Relaxed);
        if let Err(ref err) = res {
            self.errors.fetch_add(1, Ordering::Relaxed);
            self.record_error(err);
        }
        res
    }

    /// Invoke optional `on_snapshot() -> string` if both `on_snapshot` and `on_restore` exist.
    pub(crate) fn capture_optional_state(&self) -> Result<Option<Vec<u8>>, LuaError> {
        let has_snap = self.has_function("on_snapshot")?;
        let has_rest = self.has_function("on_restore")?;
        if has_snap != has_rest {
            return Err(LuaError::InvalidConfig(
                "Lua script must define both `on_snapshot` and `on_restore`, or neither"
                    .to_string(),
            ));
        }
        if !has_snap {
            return Ok(None);
        }
        match self.call("on_snapshot", LuaMultiValue::new())? {
            LuaValue::Bytes(bytes) => Ok(Some(bytes)),
            other => Err(LuaError::Runtime(format!(
                "on_snapshot must return a string/bytes, got {}",
                other.type_name()
            ))),
        }
    }

    /// Invoke `on_restore(payload)` when `payload` is `Some`.
    pub(crate) fn restore_optional_state(&self, payload: Option<Vec<u8>>) -> Result<(), LuaError> {
        let Some(bytes) = payload else {
            return Ok(());
        };
        if !self.has_function("on_restore")? {
            return Err(LuaError::NotFound(
                "snapshot contains Lua state payload but `on_restore` is not defined".to_string(),
            ));
        }
        let _ignored = self.call("on_restore", cit_lua::LuaBytes::from(bytes))?;
        Ok(())
    }
}

fn invoke_slot_locked(
    lua: &mut Lua,
    invoke_fn: LuaFunctionRef,
    slot_key: &str,
    extra_lua_args: Vec<LuaValue>,
) -> Result<LuaValue, LuaError> {
    let mut all_args = Vec::with_capacity(extra_lua_args.len().saturating_add(1));
    all_args.push(LuaValue::Bytes(slot_key.as_bytes().to_vec()));
    all_args.extend(extra_lua_args);
    invoke_fn
        .call::<LuaValue>(lua, LuaMultiValue(all_args))
        .map_err(map_cit_error)
}

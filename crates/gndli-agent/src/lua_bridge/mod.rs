// SPDX-License-Identifier: MIT OR Apache-2.0
//! Sandboxed Lua 5.4 scripting bridge wrapping `gndli-lua` for `gndli-agent` and `gndli-cli`.
//!
//! Available when `feature = "lua"` is enabled (`lua-jit` additionally enables `gndli-lua/jit`
//! while keeping `--features lua` clean on `wasm32-unknown-unknown`). All script file loads
//! reject symlinks, non-regular files, files exceeding [`MAX_LUA_SCRIPT_BYTES`], and invalid
//! UTF-8. Under [`SandboxMode::Secure`], non-JITted `cit-lua` interpreter execution (`--features
//! lua` without `lua-jit`) is permitted with [`LuaIoMode::Sandboxed`] or [`LuaIoMode::Memory`],
//! while `lua-jit` codegen and [`LuaIoMode::ScopedDir`] host disk access are rejected.

mod periph_probe;

use std::collections::BTreeSet;
use std::fs;
use std::io::Read as _;
use std::path::Path;
use std::sync::{Arc, Mutex};

use periph_probe::{install_probe_periph_stubs, try_parse_pure_peripheral_source};

use gndli_emu::{DefaultUserOpHandler, SyscallHandler};
use gndli_lua::lua_int_to_u64;
pub use gndli_lua::{
    DEFAULT_MAX_FUEL, DEFAULT_MAX_MEMORY_BYTES, DEFAULT_PERIPHERAL_IRQ, DEFAULT_SECURE_LUA_FUEL,
    DEFAULT_SECURE_LUA_MEMORY_BYTES, ExecutionMode, HookAction, HookId, HookKind, HookRunOutcome,
    LuaCodeInjector, LuaConfig, LuaEngine, LuaError, LuaGuestHookBridge, LuaHookRegistry,
    LuaIoMode, LuaModuleId, LuaPayloadTransform, LuaPeripheral, LuaSandbox, LuaSyscallHandler,
    LuaTelemetry, LuaUserOpHandler, LuaValue, MAX_SECURE_LUA_FUEL, MAX_SECURE_LUA_MEMORY_BYTES,
    MAX_TRANSFORM_BYTES, apply_chain, configure_jit_for_lua_userops,
};
use gndli_system::Peripheral;
use serde::{Deserialize, Serialize};

use crate::error::{AgentError, SANDBOX_VIOLATION_PREFIX};
use crate::sandbox::SandboxMode;
use crate::session_emu::{EmuRunSummary, SysBootSummary};

/// Default per-invocation Lua instruction/backedge fuel cap (`1_000_000`).
pub const DEFAULT_LUA_FUEL: u64 = DEFAULT_MAX_FUEL;

/// Maximum Lua script file size accepted by [`read_lua_script_file`] (`1 MiB`).
pub const MAX_LUA_SCRIPT_BYTES: usize = 1024 * 1024;

/// Maximum total `gndli.*` userop and hook registrations accepted from a single script.
pub const MAX_LUA_REGISTRATIONS: usize = 256;

/// Default MMIO window size for a Lua peripheral when `periph_size` is omitted (`4 KiB`).
pub const DEFAULT_LUA_PERIPHERAL_SIZE: u64 = 0x1000;

/// Maximum MMIO window size permitted for a Lua peripheral (`16 MiB`).
pub const MAX_LUA_PERIPHERAL_SIZE: u64 = 16 * 1024 * 1024;

const HOST_REG_MOD: &str = "__gndli_lua_host";

const SEED_GNDLI_LUA: &str = r#"
__gndli_reg_userops = {}
__gndli_reg_hooks = {}
do
    local base_gndli = gndli
    local impl = {
        Action = base_gndli.Action,
        UserOp = base_gndli.UserOp,
        Syscall = base_gndli.Syscall,
        on_userop = function(name, fn)
            if type(name) ~= "string" or name == "" then
                error("gndli.on_userop: name must be a non-empty string")
            end
            if type(fn) ~= "function" then
                error("gndli.on_userop: handler must be a function")
            end
            local slot = __gndli_lua_host.reg_userop(name)
            __gndli_reg_userops[slot] = fn
        end,
        hook_addr = function(addr, fn)
            if type(addr) ~= "number" then
                error("gndli.hook_addr: addr must be an integer")
            end
            if type(fn) ~= "function" then
                error("gndli.hook_addr: handler must be a function")
            end
            local slot = __gndli_lua_host.reg_code_hook(addr)
            __gndli_reg_hooks[slot] = fn
        end,
        hook_range = function(start_addr, end_addr, fn)
            if type(start_addr) ~= "number" or type(end_addr) ~= "number" then
                error("gndli.hook_range: bounds must be integers")
            end
            if type(fn) ~= "function" then
                error("gndli.hook_range: handler must be a function")
            end
            local slot = __gndli_lua_host.reg_range_hook(start_addr, end_addr)
            __gndli_reg_hooks[slot] = fn
        end,
        hook_block = function(fn)
            if type(fn) ~= "function" then
                error("gndli.hook_block: handler must be a function")
            end
            local slot = __gndli_lua_host.reg_block_hook()
            __gndli_reg_hooks[slot] = fn
        end,
    }
    gndli = setmetatable({}, {
        __index = impl,
        __newindex = function()
            error("gndli table is read-only")
        end,
        __metatable = false,
    })
end
"#;

/// Convert a [`LuaError`] into an [`AgentError`].
#[must_use]
pub fn map_lua_error(err: LuaError) -> AgentError {
    match err {
        LuaError::InvalidConfig(msg) => AgentError::InvalidArgument(msg),
        LuaError::NotFound(msg) => AgentError::NotFound {
            kind: "lua",
            id: msg,
        },
        LuaError::Poisoned(msg) => AgentError::LockPoisoned(msg),
        other => AgentError::InvalidArgument(other.to_string()),
    }
}

/// Verify Lua scripting is allowed under `sandbox`.
///
/// Under [`SandboxMode::Secure`], non-JITted `cit-lua` interpreter mode (`--features lua` without
/// `lua-jit`) is permitted; `lua-jit` builds are rejected (even when `trusted = true`) because
/// `--secure` forbids JIT code generation. Callers must also pair this with
/// [`check_lua_io_sandbox`] and `ensure_secure_interpreter_only` to block `--lua-dir` and any
/// unified `cit-lua/jit` feature.
pub fn check_lua_sandbox(sandbox: SandboxMode, _trusted: bool) -> Result<(), AgentError> {
    ensure_secure_no_lua_jit(sandbox)
}

/// Reject [`LuaIoMode::ScopedDir`] host filesystem access when [`SandboxMode::Secure`] is active.
pub fn check_lua_io_sandbox(io_mode: &LuaIoMode, sandbox: SandboxMode) -> Result<(), AgentError> {
    if sandbox.is_secure() && matches!(io_mode, LuaIoMode::ScopedDir(_)) {
        return Err(AgentError::InvalidArgument(format!(
            "{SANDBOX_VIOLATION_PREFIX}host filesystem access for Lua (--lua-dir) is forbidden in --secure mode; use --lua-memfs for an isolated in-memory filesystem"
        )));
    }
    Ok(())
}

/// Build a validated [`LuaConfig`] based on [`LuaConfig::default`] with `max_fuel`.
pub fn lua_config_with_fuel(max_fuel: u64) -> Result<LuaConfig, AgentError> {
    let config = LuaConfig {
        max_fuel,
        ..LuaConfig::default()
    };
    config.validate().map_err(map_lua_error)?;
    Ok(config)
}

pub(crate) fn ensure_secure_no_lua_jit(sandbox: SandboxMode) -> Result<(), AgentError> {
    if sandbox.is_secure() && cfg!(feature = "lua-jit") {
        return Err(AgentError::InvalidArgument(format!(
            "{SANDBOX_VIOLATION_PREFIX}Lua JIT (--features lua-jit) is forbidden in --secure mode; rebuild with non-JIT `--features lua` to run sandboxed Lua in interpreter mode"
        )));
    }
    Ok(())
}

pub(crate) fn ensure_secure_interpreter_only(
    engine: &LuaEngine,
    sandbox: SandboxMode,
) -> Result<(), AgentError> {
    ensure_secure_no_lua_jit(sandbox)?;
    check_lua_io_sandbox(&engine.config().io_mode, sandbox)?;
    if sandbox.is_secure()
        && engine.execution_mode().map_err(map_lua_error)? != ExecutionMode::Interpreter
    {
        return Err(AgentError::InvalidArgument(format!(
            "{SANDBOX_VIOLATION_PREFIX}Lua JIT execution is forbidden in --secure mode; rebuild with non-JIT `--features lua` to run sandboxed Lua in interpreter mode"
        )));
    }
    Ok(())
}

pub(crate) fn prepare_secure_lua_config(
    mut config: LuaConfig,
    sandbox: SandboxMode,
) -> Result<LuaConfig, AgentError> {
    if sandbox.is_secure() {
        ensure_secure_no_lua_jit(sandbox)?;
        check_lua_io_sandbox(&config.io_mode, sandbox)?;
        config.enable_jit = false;
        let probe_cfg = LuaConfig {
            io_mode: LuaIoMode::Sandboxed,
            ..config.clone()
        };
        let probe = LuaEngine::new(probe_cfg).map_err(map_lua_error)?;
        ensure_secure_interpreter_only(&probe, sandbox)?;
    }
    Ok(config)
}

/// Construct a new sandboxed [`LuaEngine`] after verifying `sandbox` policy.
///
/// Under [`SandboxMode::Secure`], allows non-JITted `cit-lua` interpreter mode (`--features lua`
/// without `lua-jit`) with [`LuaIoMode::Sandboxed`] or [`LuaIoMode::Memory`], forcing
/// `enable_jit = false` and verifying [`ExecutionMode::Interpreter`] (rejecting `lua-jit` and
/// Cargo feature unification with `cit-lua/jit`, as well as [`LuaIoMode::ScopedDir`]).
pub fn new_lua_engine(
    config: LuaConfig,
    sandbox: SandboxMode,
    trusted: bool,
) -> Result<Arc<LuaEngine>, AgentError> {
    check_lua_sandbox(sandbox, trusted)?;
    ensure_secure_no_lua_jit(sandbox)?;
    check_lua_io_sandbox(&config.io_mode, sandbox)?;
    if sandbox.is_secure() {
        let fuel = config.max_fuel.min(MAX_SECURE_LUA_FUEL);
        let mem = config.max_memory_bytes.min(MAX_SECURE_LUA_MEMORY_BYTES);
        let sb = LuaSandbox::secure()
            .with_fuel(fuel)
            .map_err(map_lua_error)?
            .with_memory_bytes(mem)
            .map_err(map_lua_error)?
            .with_memfs(matches!(config.io_mode, LuaIoMode::Memory));
        let engine = sb.build_engine().map(Arc::new).map_err(map_lua_error)?;
        ensure_secure_interpreter_only(&engine, sandbox)?;
        return Ok(engine);
    }
    config.validate().map_err(map_lua_error)?;
    let engine = LuaEngine::new(config)
        .map(Arc::new)
        .map_err(map_lua_error)?;
    Ok(engine)
}

/// Read a bounded, non-symlink UTF-8 Lua script from `path`.
///
/// Rejects `lua-jit` under [`SandboxMode::Secure`], and always rejects symlinks (leaf or
/// ancestor), non-regular files, files larger than [`MAX_LUA_SCRIPT_BYTES`], empty files, NUL
/// bytes, and invalid UTF-8 (even in [`SandboxMode::Standard`]).
pub fn read_lua_script_file(
    path: &Path,
    sandbox: SandboxMode,
    trusted: bool,
) -> Result<String, AgentError> {
    check_lua_sandbox(sandbox, trusted)?;
    if path.as_os_str().is_empty() {
        return Err(AgentError::InvalidArgument(
            "Lua script path must not be empty".to_string(),
        ));
    }
    let validated = crate::sandbox::validate_no_symlink_path(path, false).map_err(|err| {
        match err {
            crate::sandbox::NoSymlinkPathError::Symlink(p) => {
                let msg = if sandbox.is_secure() {
                    format!(
                        "{SANDBOX_VIOLATION_PREFIX}symlink input `{}` is forbidden in --secure mode",
                        p.display()
                    )
                } else {
                    format!("Lua script `{}` must not traverse symlink `{}`", path.display(), p.display())
                };
                AgentError::InvalidArgument(msg)
            }
            crate::sandbox::NoSymlinkPathError::ParentAfterMissing(p) => {
                AgentError::InvalidArgument(format!(
                    "refusing `..` after missing component in Lua script path `{}`",
                    p.display()
                ))
            }
            crate::sandbox::NoSymlinkPathError::NotADirectory(p) => {
                AgentError::InvalidArgument(format!(
                    "non-directory ancestor `{}` in Lua script path `{}`",
                    p.display(),
                    path.display()
                ))
            }
            crate::sandbox::NoSymlinkPathError::Io(io_err) => AgentError::Io(io_err),
        }
    })?;
    if !validated.missing.is_empty() || validated.existing.as_os_str().is_empty() {
        return Err(AgentError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("Lua script `{}` does not exist", path.display()),
        )));
    }
    let open_path = validated.existing;
    let lmeta = fs::symlink_metadata(&open_path)?;
    if lmeta.file_type().is_symlink() {
        let msg = if sandbox.is_secure() {
            format!(
                "{SANDBOX_VIOLATION_PREFIX}symlink input `{}` is forbidden in --secure mode",
                path.display()
            )
        } else {
            format!("Lua script `{}` must not be a symlink", path.display())
        };
        return Err(AgentError::InvalidArgument(msg));
    }
    if !lmeta.is_file() {
        let msg = if sandbox.is_secure() {
            format!(
                "{SANDBOX_VIOLATION_PREFIX}non-regular input `{}` is forbidden in --secure mode",
                path.display()
            )
        } else {
            format!("Lua script `{}` is a non-regular file", path.display())
        };
        return Err(AgentError::InvalidArgument(msg));
    }
    let file = {
        let mut oo = fs::OpenOptions::new();
        let _r = oo.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            let _f = oo.custom_flags(crate::sandbox::o_nofollow_flag());
        }
        oo.open(&open_path)?
    };
    let fmeta = file.metadata()?;
    if !fmeta.is_file() {
        return Err(AgentError::InvalidArgument(format!(
            "Lua script `{}` is not a regular file",
            path.display()
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        if lmeta.dev() != fmeta.dev() || lmeta.ino() != fmeta.ino() {
            return Err(AgentError::InvalidArgument(format!(
                "Lua script `{}` changed while opening (possible symlink swap)",
                path.display()
            )));
        }
    }
    #[cfg(not(unix))]
    {
        let _unused = lmeta;
    }
    let limit_u64 = MAX_LUA_SCRIPT_BYTES as u64;
    if fmeta.len() > limit_u64 {
        return Err(AgentError::InvalidArgument(format!(
            "Lua script `{}` exceeds maximum size of {MAX_LUA_SCRIPT_BYTES} bytes",
            path.display()
        )));
    }
    let cap = limit_u64.saturating_add(1);
    let initial = usize::try_from(fmeta.len()).unwrap_or(0).min(64 * 1024);
    let mut buf = Vec::with_capacity(initial);
    let _read = file.take(cap).read_to_end(&mut buf)?;
    if buf.len() > MAX_LUA_SCRIPT_BYTES {
        return Err(AgentError::InvalidArgument(format!(
            "Lua script `{}` exceeds maximum size of {MAX_LUA_SCRIPT_BYTES} bytes",
            path.display()
        )));
    }
    if buf.contains(&0) {
        return Err(AgentError::InvalidArgument(format!(
            "Lua script `{}` contains embedded NUL bytes",
            path.display()
        )));
    }
    let text = String::from_utf8(buf).map_err(|err| {
        AgentError::InvalidArgument(format!(
            "Lua script `{}` is not valid UTF-8: {err}",
            path.display()
        ))
    })?;
    if text.trim().is_empty() {
        return Err(AgentError::InvalidArgument(format!(
            "Lua script `{}` is empty",
            path.display()
        )));
    }
    Ok(text)
}

/// Load a [`LuaPeripheral`] from a non-symlink script file using `config`.
pub fn load_lua_peripheral_file(
    path: &Path,
    name: &str,
    base: u64,
    size: u64,
    config: LuaConfig,
    sandbox: SandboxMode,
    trusted: bool,
) -> Result<LuaPeripheral, AgentError> {
    let source = read_lua_script_file(path, sandbox, trusted)?;
    let config = prepare_secure_lua_config(config, sandbox)?;
    LuaPeripheral::from_source(name, base, size, &source, config).map_err(map_lua_error)
}

/// Load a bounded [`LuaPayloadTransform`] from a non-symlink script file using `config`.
pub fn load_lua_transform_file(
    path: &Path,
    max_output_bytes: usize,
    config: LuaConfig,
    sandbox: SandboxMode,
    trusted: bool,
) -> Result<LuaPayloadTransform, AgentError> {
    let source = read_lua_script_file(path, sandbox, trusted)?;
    let config = prepare_secure_lua_config(config, sandbox)?;
    LuaPayloadTransform::from_source(&source, max_output_bytes, config).map_err(map_lua_error)
}

/// Apply an ordered chain of [`LuaPayloadTransform`] stages to `input`.
pub fn apply_lua_transform_chain(
    input: &[u8],
    transforms: &[LuaPayloadTransform],
) -> Result<Vec<u8>, AgentError> {
    apply_chain(input, transforms).map_err(map_lua_error)
}

struct RegisteredUserOp {
    name: String,
    slot: u64,
}

struct RegisteredHook {
    kind: HookKind,
    slot: u64,
}

#[derive(Default)]
struct RegistrationState {
    next_userop_slot: u64,
    next_hook_slot: u64,
    userops: Vec<RegisteredUserOp>,
    hooks: Vec<RegisteredHook>,
    frozen: bool,
}

impl RegistrationState {
    fn check_open(&self) -> Result<(), String> {
        if self.frozen {
            return Err("gndli.* registration is only allowed during script load".to_string());
        }
        let total = self.userops.len().saturating_add(self.hooks.len());
        if total >= MAX_LUA_REGISTRATIONS {
            return Err(format!(
                "exceeded maximum of {MAX_LUA_REGISTRATIONS} Lua registrations"
            ));
        }
        Ok(())
    }
}

/// Record describing a Lua hook that halted emulation via [`HookAction::Stop`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LuaHookStop {
    /// Raw numeric identifier of the [`HookId`] that stopped execution.
    pub hook_id: u64,
    /// Guest address (lowercase hex) where execution stopped.
    pub addr: String,
}

/// Structured report attached to CLI and session Lua emulation runs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LuaRunReport {
    /// Source file path or label, when loaded from disk.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub script: Option<String>,
    /// Active `cit-lua` execution mode (`Interpreter`, `NativeJit`, or `WasmJit`).
    pub execution_mode: String,
    /// Sorted names of SLEIGH `CALLOTHER` userops registered by the script.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub userops: Vec<String>,
    /// Number of address, range, or block hooks installed in [`LuaHookRegistry`].
    pub hooks: usize,
    /// `true` when `on_insn` or `on_edge` was attached via [`LuaCodeInjector`].
    pub code_injector: bool,
    /// Last Lua runtime error captured by [`LuaCodeInjector::take_last_error`], if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code_injector_error: Option<String>,
    /// `true` when `on_syscall` was attached via [`LuaSyscallHandler`].
    pub syscall_handler: bool,
    /// Attached MMIO peripheral descriptor (`name@0xADDR`), if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peripheral: Option<String>,
    /// Hook that requested [`HookAction::Stop`], if execution ended on a hook stop.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stopped_by_hook: Option<LuaHookStop>,
    /// Captured `print(...)` output from the sandboxed Lua VM(s).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub output: String,
    /// Cumulative Lua invocation, fuel, and error counters.
    pub telemetry: LuaTelemetry,
}

/// Combined outcome returned by [`crate::ProjectSession::emu_run_with_lua`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LuaEmuRunOutcome {
    /// Standard emulation summary.
    pub summary: EmuRunSummary,
    /// Lua execution telemetry, registrations, and captured output.
    pub lua: LuaRunReport,
}

/// Combined outcome returned by [`crate::ProjectSession::sys_boot_with_lua`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LuaSysBootOutcome {
    /// Standard full-system boot summary.
    pub summary: SysBootSummary,
    /// Lua execution telemetry, registrations, and captured output.
    pub lua: LuaRunReport,
    /// Optional kernel sanitizer findings when combined with `--kasan`/`--kmsan`/`--ktsan`/`--kmemleak`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sanitizers: Option<gndli_system::sys_sanitizers::SysSanitizerReport>,
}

struct PeripheralSpec {
    name: String,
    base: u64,
    size: u64,
    irq: u32,
}

pub(crate) struct BuiltPeripheral {
    pub(crate) peripheral: LuaPeripheral,
    pub(crate) engine: Arc<LuaEngine>,
    pub(crate) descriptor: String,
}

/// Validated, initialized Lua 5.4 script ready to attach to `emu` or `sys`.
///
/// Scripts may register extensions via `gndli.on_userop(name, fn)`,
/// `gndli.hook_addr(addr, fn)`, `gndli.hook_range(start, end_excl, fn)`, and
/// `gndli.hook_block(fn)`, and/or define convention globals `on_block(emu, addr)`,
/// `on_insn(addr, mnemonic, len, icount)`, `on_edge(from, to, is_indirect)`,
/// `on_syscall(emu, kind, imm)`, or `on_read(offset, size)` + `on_write(offset, size, val)`.
pub struct LoadedLuaScript {
    label: Option<String>,
    default_periph_name: String,
    source: String,
    config: LuaConfig,
    trusted: bool,
    engine: Arc<LuaEngine>,
    userops: Vec<RegisteredUserOp>,
    hooks: Vec<RegisteredHook>,
    has_on_block: bool,
    has_code_injector: bool,
    has_syscall_handler: bool,
    has_peripheral: bool,
    deferred_periph: bool,
    static_periph_name: Option<String>,
    static_periph_base: Option<u64>,
    static_periph_size: Option<u64>,
    static_periph_irq: Option<u32>,
}

impl LoadedLuaScript {
    /// Read, validate, and initialize a Lua script from `path` with fuel cap `max_fuel`.
    pub fn from_file(
        path: &Path,
        max_fuel: u64,
        sandbox: SandboxMode,
        trusted: bool,
    ) -> Result<Self, AgentError> {
        Self::from_file_with_io(path, max_fuel, LuaIoMode::Sandboxed, sandbox, trusted)
    }

    /// Read, validate, and initialize a Lua script from `path` with `max_fuel` and `io_mode`.
    pub fn from_file_with_io(
        path: &Path,
        max_fuel: u64,
        io_mode: LuaIoMode,
        sandbox: SandboxMode,
        trusted: bool,
    ) -> Result<Self, AgentError> {
        check_lua_io_sandbox(&io_mode, sandbox)?;
        let source = read_lua_script_file(path, sandbox, trusted)?;
        let default_name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("lua-periph")
            .to_string();
        let mut loaded = Self::from_source_with_io(
            Some(path.display().to_string()),
            source,
            max_fuel,
            io_mode,
            sandbox,
            trusted,
        )?;
        loaded.default_periph_name = default_name;
        Ok(loaded)
    }

    /// Validate and initialize a Lua script from in-memory UTF-8 `source`.
    pub fn from_source(
        label: Option<String>,
        source: String,
        max_fuel: u64,
        sandbox: SandboxMode,
        trusted: bool,
    ) -> Result<Self, AgentError> {
        Self::from_source_with_io(
            label,
            source,
            max_fuel,
            LuaIoMode::Sandboxed,
            sandbox,
            trusted,
        )
    }

    /// Validate and initialize a Lua script from in-memory UTF-8 `source` with `io_mode`.
    pub fn from_source_with_io(
        label: Option<String>,
        source: String,
        max_fuel: u64,
        io_mode: LuaIoMode,
        sandbox: SandboxMode,
        trusted: bool,
    ) -> Result<Self, AgentError> {
        check_lua_sandbox(sandbox, trusted)?;
        check_lua_io_sandbox(&io_mode, sandbox)?;
        if source.len() > MAX_LUA_SCRIPT_BYTES {
            return Err(AgentError::InvalidArgument(format!(
                "Lua script exceeds maximum size of {MAX_LUA_SCRIPT_BYTES} bytes"
            )));
        }
        if source.as_bytes().contains(&0) {
            return Err(AgentError::InvalidArgument(
                "Lua script contains embedded NUL bytes".to_string(),
            ));
        }
        if source.trim().is_empty() {
            return Err(AgentError::InvalidArgument(
                "Lua script is empty".to_string(),
            ));
        }
        if sandbox.is_secure() {
            gndli_lua::LuaSandbox::validate_source(&source).map_err(map_lua_error)?;
        }
        let mut config = LuaConfig {
            max_fuel,
            io_mode,
            ..LuaConfig::default()
        };
        config.validate().map_err(map_lua_error)?;
        if sandbox.is_secure() {
            config.enable_jit = false;
        }
        let engine = new_lua_engine(config.clone(), sandbox, trusted)?;

        // Avoid double-executing pure peripheral scripts (which may invoke `periph.*` or
        // `raise_irq` at top level): when static analysis sees `on_read` + `on_write` without
        // non-peripheral hooks and without dynamic `periph_*` expressions, compile-check the
        // script inside a closure without executing it so `LuaPeripheral::from_source` executes
        // top-level code exactly once against the real `periph` host module.
        if let Some(meta) = try_parse_pure_peripheral_source(&source)? {
            let compile_check = format!("return function()\n{source}\nend");
            let _compiled = engine.eval(&compile_check).map_err(map_lua_error)?;
            return Ok(Self {
                label,
                default_periph_name: "lua-periph".to_string(),
                source,
                config,
                trusted,
                engine,
                userops: Vec::new(),
                hooks: Vec::new(),
                has_on_block: false,
                has_code_injector: false,
                has_syscall_handler: false,
                has_peripheral: true,
                deferred_periph: true,
                static_periph_name: meta.name,
                static_periph_base: meta.base,
                static_periph_size: meta.size,
                static_periph_irq: meta.irq,
            });
        }

        let state = Arc::new(Mutex::new(RegistrationState::default()));
        install_registration_host_fns(&engine, &state)?;
        install_probe_periph_stubs(&engine)?;
        engine.exec(SEED_GNDLI_LUA).map_err(map_lua_error)?;
        engine.exec(&source).map_err(map_lua_error)?;

        let userops;
        let hooks;
        {
            let mut guard = state
                .lock()
                .map_err(|err| AgentError::LockPoisoned(err.to_string()))?;
            guard.frozen = true;
            userops = core::mem::take(&mut guard.userops);
            hooks = core::mem::take(&mut guard.hooks);
        }

        let has_on_block = engine.has_function("on_block").map_err(map_lua_error)?;
        let has_on_insn = engine.has_function("on_insn").map_err(map_lua_error)?;
        let has_on_edge = engine.has_function("on_edge").map_err(map_lua_error)?;
        let has_on_mem_read = engine.has_function("on_mem_read").map_err(map_lua_error)?;
        let has_on_mem_write = engine.has_function("on_mem_write").map_err(map_lua_error)?;
        let has_on_fault = engine.has_function("on_fault").map_err(map_lua_error)?;
        let has_syscall_handler = engine.has_function("on_syscall").map_err(map_lua_error)?;
        let has_on_read = engine.has_function("on_read").map_err(map_lua_error)?;
        let has_on_write = engine.has_function("on_write").map_err(map_lua_error)?;
        if has_on_read != has_on_write {
            return Err(AgentError::InvalidArgument(
                "Lua peripheral script must define both `on_read(offset, size)` and `on_write(offset, size, val)`"
                    .to_string(),
            ));
        }
        let has_code_injector =
            has_on_insn || has_on_edge || has_on_mem_read || has_on_mem_write || has_on_fault;
        let has_peripheral = has_on_read && has_on_write;
        if has_peripheral
            && (!userops.is_empty()
                || !hooks.is_empty()
                || has_on_block
                || has_code_injector
                || has_syscall_handler)
        {
            return Err(AgentError::InvalidArgument(
                "Lua peripheral script (`on_read`/`on_write`) runs in an isolated engine and cannot mix with `gndli.*`, `on_block`, `on_insn`, `on_edge`, or `on_syscall` hooks"
                    .to_string(),
            ));
        }

        Ok(Self {
            label,
            default_periph_name: "lua-periph".to_string(),
            source,
            config,
            trusted,
            engine,
            userops,
            hooks,
            has_on_block,
            has_code_injector,
            has_syscall_handler,
            has_peripheral,
            deferred_periph: false,
            static_periph_name: None,
            static_periph_base: None,
            static_periph_size: None,
            static_periph_irq: None,
        })
    }

    /// Borrow the initialized sandboxed [`LuaEngine`].
    #[must_use]
    pub const fn engine(&self) -> &Arc<LuaEngine> {
        &self.engine
    }

    /// Return the active [`LuaConfig`].
    #[must_use]
    pub fn config(&self) -> LuaConfig {
        self.config.clone()
    }

    /// Return whether this script was explicitly marked trusted for [`SandboxMode::Secure`].
    #[must_use]
    pub const fn is_trusted(&self) -> bool {
        self.trusted
    }

    /// Return sorted unique SLEIGH userop names registered by this script.
    #[must_use]
    pub fn userop_names(&self) -> Vec<String> {
        let unique: BTreeSet<&str> = self.userops.iter().map(|u| u.name.as_str()).collect();
        unique.into_iter().map(str::to_string).collect()
    }

    /// Return total number of hooks registered (including top-level `on_block`).
    #[must_use]
    pub fn hook_count(&self) -> usize {
        self.hooks
            .len()
            .saturating_add(usize::from(self.has_on_block))
    }

    /// Return `true` when at least one hook is registered and EVERY hook is an exact-address
    /// `HookKind::Address` hook (eligible for [`LuaHookRegistry::run_jit`]).
    #[must_use]
    pub(crate) fn all_hooks_are_exact_address(&self) -> bool {
        !self.has_on_block
            && !self.hooks.is_empty()
            && self
                .hooks
                .iter()
                .all(|h| matches!(h.kind, HookKind::Address { .. }))
    }

    /// Return `true` when `on_insn` or `on_edge` is defined.
    #[must_use]
    pub const fn has_code_injector(&self) -> bool {
        self.has_code_injector
    }

    /// Return `true` when `on_syscall` is defined.
    #[must_use]
    pub const fn has_syscall_handler(&self) -> bool {
        self.has_syscall_handler
    }

    /// Return `true` when both `on_read` and `on_write` are defined.
    #[must_use]
    pub const fn has_peripheral(&self) -> bool {
        self.has_peripheral
    }

    /// Build a [`LuaUserOpHandler`] for registered `gndli.on_userop` callbacks, if any.
    pub fn build_userop_handler(&self) -> Result<Option<LuaUserOpHandler>, AgentError> {
        if self.userops.is_empty() {
            return Ok(None);
        }
        let mut handler = LuaUserOpHandler::with_engine(Arc::clone(&self.engine))
            .map_err(map_lua_error)?
            .with_fallback(Box::new(DefaultUserOpHandler));
        for entry in &self.userops {
            let expr = format!("return __gndli_reg_userops[{}]", entry.slot);
            handler
                .register(entry.name.clone(), &expr)
                .map_err(map_lua_error)?;
        }
        Ok(Some(handler))
    }

    /// Build a [`LuaHookRegistry`] for `gndli.hook_*` and `on_block` callbacks, if any.
    pub fn build_hook_registry(&self) -> Result<Option<LuaHookRegistry>, AgentError> {
        if self.hooks.is_empty() && !self.has_on_block {
            return Ok(None);
        }
        let mut registry =
            LuaHookRegistry::with_engine(Arc::clone(&self.engine)).map_err(map_lua_error)?;
        for entry in &self.hooks {
            let expr = format!("return __gndli_reg_hooks[{}]", entry.slot);
            let _id: HookId = match entry.kind {
                HookKind::Address { addr } => registry.add_code_hook(addr, &expr),
                HookKind::Range {
                    start,
                    end_exclusive,
                } => registry.add_range_hook(start, end_exclusive, &expr),
                HookKind::Block => registry.add_block_hook(&expr),
            }
            .map_err(map_lua_error)?;
        }
        if self.has_on_block {
            let _id: HookId = registry
                .add_block_hook("return on_block")
                .map_err(map_lua_error)?;
        }
        Ok(Some(registry))
    }

    /// Build a passive [`LuaCodeInjector`] for `on_insn`/`on_edge`/`on_mem_*`/`on_fault`, if any.
    pub fn build_code_injector(&self) -> Result<Option<LuaCodeInjector>, AgentError> {
        if !self.has_code_injector {
            return Ok(None);
        }
        LuaCodeInjector::from_engine(Arc::clone(&self.engine))
            .map(Some)
            .map_err(map_lua_error)
    }

    /// Build a [`LuaGuestHookBridge`] connecting `on_syscall`, `on_syscall_exit`, and
    /// `on_mock_net` to [`gndli_emu::LinuxUserEnv`].
    pub fn build_guest_hook_bridge(&self) -> Result<LuaGuestHookBridge, AgentError> {
        LuaGuestHookBridge::from_engine(Arc::clone(&self.engine)).map_err(map_lua_error)
    }

    pub(crate) fn build_syscall_handler(
        &self,
        fallback: Option<Box<dyn SyscallHandler>>,
    ) -> Result<Option<LuaSyscallHandler>, AgentError> {
        if !self.has_syscall_handler {
            return Ok(None);
        }
        let mut handler =
            LuaSyscallHandler::with_engine(Arc::clone(&self.engine)).map_err(map_lua_error)?;
        handler
            .set_handler("return on_syscall")
            .map_err(map_lua_error)?;
        handler.set_fallback(fallback);
        Ok(Some(handler))
    }

    fn read_peripheral_spec(&self, board: &str) -> Result<PeripheralSpec, AgentError> {
        let default_base = match board {
            "cortex_m33_tz" => 0x3100_0000,
            _ => 0x6100_0000,
        };
        if self.deferred_periph {
            let name = self
                .static_periph_name
                .clone()
                .unwrap_or_else(|| self.default_periph_name.clone());
            let base = self.static_periph_base.unwrap_or(default_base);
            let size = self
                .static_periph_size
                .unwrap_or(DEFAULT_LUA_PERIPHERAL_SIZE);
            if size == 0 || size > MAX_LUA_PERIPHERAL_SIZE {
                return Err(AgentError::InvalidArgument(format!(
                    "periph_size {size:#x} must be in 1..={MAX_LUA_PERIPHERAL_SIZE:#x}"
                )));
            }
            let irq = self.static_periph_irq.unwrap_or(DEFAULT_PERIPHERAL_IRQ);
            return Ok(PeripheralSpec {
                name,
                base,
                size,
                irq,
            });
        }
        let name = match self
            .engine
            .get_global::<LuaValue>("periph_name")
            .map_err(map_lua_error)?
        {
            LuaValue::Nil => self.default_periph_name.clone(),
            LuaValue::Bytes(raw) => {
                let s = String::from_utf8(raw).map_err(|err| {
                    AgentError::InvalidArgument(format!("periph_name must be valid UTF-8: {err}"))
                })?;
                if s.trim().is_empty() {
                    return Err(AgentError::InvalidArgument(
                        "periph_name must not be empty".to_string(),
                    ));
                }
                s
            }
            other => {
                return Err(AgentError::InvalidArgument(format!(
                    "periph_name must be a string, got {}",
                    other.type_name()
                )));
            }
        };
        let base = read_opt_u64_global(&self.engine, "periph_base", default_base)?;
        let size = read_opt_u64_global(&self.engine, "periph_size", DEFAULT_LUA_PERIPHERAL_SIZE)?;
        if size == 0 || size > MAX_LUA_PERIPHERAL_SIZE {
            return Err(AgentError::InvalidArgument(format!(
                "periph_size {size:#x} must be in 1..={MAX_LUA_PERIPHERAL_SIZE:#x}"
            )));
        }
        let irq_u64 = read_opt_u64_global(
            &self.engine,
            "periph_irq",
            u64::from(DEFAULT_PERIPHERAL_IRQ),
        )?;
        let irq = u32::try_from(irq_u64).map_err(|err| {
            AgentError::InvalidArgument(format!("periph_irq {irq_u64} exceeds u32: {err}"))
        })?;
        Ok(PeripheralSpec {
            name,
            base,
            size,
            irq,
        })
    }

    pub(crate) fn build_peripheral(
        &self,
        board: &str,
        config: LuaConfig,
    ) -> Result<Option<BuiltPeripheral>, AgentError> {
        if !self.has_peripheral {
            return Ok(None);
        }
        let spec = self.read_peripheral_spec(board)?;
        let peripheral =
            LuaPeripheral::from_source(spec.name, spec.base, spec.size, &self.source, config)
                .map_err(map_lua_error)?
                .with_default_irq(spec.irq)
                .map_err(map_lua_error)?;
        let engine = Arc::clone(peripheral.engine());
        if !self.deferred_periph {
            // Discard initialization-time output already captured by `self.engine`.
            let _init_out = engine.take_output().map_err(map_lua_error)?;
        }
        let descriptor = format!("{}@{:#x}", peripheral.name(), peripheral.base());
        Ok(Some(BuiltPeripheral {
            peripheral,
            engine,
            descriptor,
        }))
    }

    pub(crate) fn finish_report(
        &self,
        periph_descriptor: Option<String>,
        periph_engine: Option<&Arc<LuaEngine>>,
        stopped_by_hook: Option<LuaHookStop>,
        code_injector: bool,
        syscall_handler: bool,
    ) -> Result<LuaRunReport, AgentError> {
        let mode = self.engine.execution_mode().map_err(map_lua_error)?;
        let mut output = self.engine.take_output().map_err(map_lua_error)?;
        let mut telemetry = self.engine.telemetry();
        if let Some(pe) = periph_engine {
            let p_out = pe.take_output().map_err(map_lua_error)?;
            output.push_str(&p_out);
            let p_tel = pe.telemetry();
            telemetry.calls = telemetry.calls.saturating_add(p_tel.calls);
            telemetry.fuel_used = telemetry.fuel_used.saturating_add(p_tel.fuel_used);
            telemetry.errors = telemetry.errors.saturating_add(p_tel.errors);
        }
        Ok(LuaRunReport {
            script: self.label.clone(),
            execution_mode: format!("{mode:?}"),
            userops: self.userop_names(),
            hooks: self.hook_count(),
            code_injector,
            code_injector_error: None,
            syscall_handler,
            peripheral: periph_descriptor,
            stopped_by_hook,
            output,
            telemetry,
        })
    }
}

fn read_opt_u64_global(
    engine: &LuaEngine,
    name: &str,
    default_val: u64,
) -> Result<u64, AgentError> {
    match engine.get_global::<LuaValue>(name).map_err(map_lua_error)? {
        LuaValue::Nil => Ok(default_val),
        LuaValue::Int(val) => Ok(lua_int_to_u64(val)),
        other => Err(AgentError::InvalidArgument(format!(
            "{name} must be an integer, got {}",
            other.type_name()
        ))),
    }
}

fn install_registration_host_fns(
    engine: &LuaEngine,
    state: &Arc<Mutex<RegistrationState>>,
) -> Result<(), AgentError> {
    let st = Arc::clone(state);
    engine
        .register_module_raw_fn(HOST_REG_MOD, "reg_userop", move |_call, args| {
            let name = match args.first() {
                Some(LuaValue::Bytes(raw)) => String::from_utf8(raw.clone())
                    .map_err(|err| format!("userop name must be UTF-8: {err}"))?,
                _ => return Err("reg_userop expects (name: string)".to_string()),
            };
            if name.trim().is_empty() {
                return Err("userop name must not be empty".to_string());
            }
            let mut guard = st
                .lock()
                .map_err(|err| format!("registration lock poisoned: {err}"))?;
            guard.check_open()?;
            guard.next_userop_slot = guard.next_userop_slot.saturating_add(1);
            let slot = guard.next_userop_slot;
            guard.userops.push(RegisteredUserOp { name, slot });
            Ok(vec![LuaValue::Int(i64::try_from(slot).unwrap_or(i64::MAX))])
        })
        .map_err(map_lua_error)?;

    let st = Arc::clone(state);
    engine
        .register_module_raw_fn(HOST_REG_MOD, "reg_code_hook", move |_call, args| {
            let addr = match args.first() {
                Some(LuaValue::Int(val)) => lua_int_to_u64(*val),
                _ => return Err("reg_code_hook expects (addr: integer)".to_string()),
            };
            push_hook_registration(&st, HookKind::Address { addr })
        })
        .map_err(map_lua_error)?;

    let st = Arc::clone(state);
    engine
        .register_module_raw_fn(HOST_REG_MOD, "reg_range_hook", move |_call, args| {
            let start = match args.first() {
                Some(LuaValue::Int(val)) => lua_int_to_u64(*val),
                _ => return Err("reg_range_hook expects (start, end_exclusive)".to_string()),
            };
            let end_exclusive = match args.get(1) {
                Some(LuaValue::Int(val)) => lua_int_to_u64(*val),
                _ => return Err("reg_range_hook expects (start, end_exclusive)".to_string()),
            };
            if start >= end_exclusive {
                return Err(format!(
                    "hook range [{start:#x}, {end_exclusive:#x}) must be non-empty"
                ));
            }
            push_hook_registration(
                &st,
                HookKind::Range {
                    start,
                    end_exclusive,
                },
            )
        })
        .map_err(map_lua_error)?;

    let st = Arc::clone(state);
    engine
        .register_module_raw_fn(HOST_REG_MOD, "reg_block_hook", move |_call, _args| {
            push_hook_registration(&st, HookKind::Block)
        })
        .map_err(map_lua_error)?;

    Ok(())
}

fn push_hook_registration(
    state: &Arc<Mutex<RegistrationState>>,
    kind: HookKind,
) -> Result<Vec<LuaValue>, String> {
    let mut guard = state
        .lock()
        .map_err(|err| format!("registration lock poisoned: {err}"))?;
    guard.check_open()?;
    guard.next_hook_slot = guard.next_hook_slot.saturating_add(1);
    let slot = guard.next_hook_slot;
    guard.hooks.push(RegisteredHook { kind, slot });
    Ok(vec![LuaValue::Int(i64::try_from(slot).unwrap_or(i64::MAX))])
}

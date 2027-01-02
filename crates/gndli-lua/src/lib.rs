// SPDX-License-Identifier: MIT OR Apache-2.0
//! Layer 4 sandboxed, JITted Lua 5.4 scripting engine powered by `cit-lua`.
//!
//! All execution stays strictly sandboxed by default (`os`, `io`, `package`, `require`, `debug`,
//! `collectgarbage`, `loadfile`, `dofile`, `load`, `coroutine`, `string.dump`, and `cit-lua`
//! internal mutator namespaces are disabled). Callers may opt into [`LuaIoMode::Memory`] (a pure
//! in-memory virtual filesystem with zero host disk access) or [`LuaIoMode::ScopedDir`] (host I/O
//! and `require` strictly confined to a single non-symlink directory), while still stripping
//! `debug`, `string.dump`, `collectgarbage`, binary chunk loading, and `cit-lua` internal
//! mutator namespaces. Deterministic per-call instruction fuel prevents infinite loops, and
//! cumulative memory caps bound heap allocations. Native targets execute via `cit`'s W^X Cranelift
//! JIT (zero `RWX` mappings) when the optional `jit` feature is enabled, while default builds and
//! `wasm32-unknown-unknown` run on the pure-Rust portable IR interpreter.

#![forbid(unsafe_code)]

mod bridge;
mod bridge_codec;
pub mod guest_hooks;
pub mod hooks;
mod hooks_adapters;
pub mod peripheral;
pub mod runtime;
mod runtime_sandbox;
pub mod sandbox;
pub mod transform;
pub mod userop;

pub use bridge::{
    core_introspection_to_lua, core_reset_options_from_lua, introspect_chip_to_lua,
    reset_chip_from_lua,
};
pub use cit_lua::{ExecutionMode, LuaBytes, LuaMultiValue, LuaTable, LuaValue};
pub use guest_hooks::LuaGuestHookBridge;
pub use hooks::{
    HOOK_SNAPSHOT_MAGIC, HookAction, HookId, HookKind, HookRunOutcome, LuaCodeInjector,
    LuaErrorSlot, LuaHookRegistry, LuaSyscallHandler, MAX_SNAPSHOT_HOOKS,
};
pub use peripheral::{
    DEFAULT_PERIPHERAL_IRQ, LuaPeripheral, MAX_PENDING_IRQS, PERIPHERAL_SNAPSHOT_MAGIC,
};
pub use runtime::{
    DEFAULT_DETERMINISTIC_SEED, DEFAULT_MAX_FUEL, DEFAULT_MAX_MEMORY_BYTES,
    DEFAULT_MAX_OUTPUT_BYTES, LuaConfig, LuaEngine, LuaError, LuaIoMode, LuaModuleId, LuaTelemetry,
    lua_int_to_u64, u64_to_lua_int,
};
pub use sandbox::{
    DEFAULT_SECURE_LUA_FUEL, DEFAULT_SECURE_LUA_MEMORY_BYTES, LuaSandbox, MAX_SECURE_LUA_FUEL,
    MAX_SECURE_LUA_MEMORY_BYTES, MAX_SECURE_LUA_SOURCE_BYTES,
};
pub use transform::{
    DEFAULT_MAX_TRANSFORM_OUTPUT_BYTES, LuaPayloadTransform, MAX_TRANSFORM_BYTES, apply_chain,
};
pub use userop::{
    FLUSH_ICACHE_SENTINEL, HALT_SENTINEL, LuaUserOpHandler, MAX_SNAPSHOT_USEROPS,
    UNHANDLED_SENTINEL, USEROP_SNAPSHOT_MAGIC, configure_jit_for_lua_userops,
    install_lua_userop_overlay,
};

/// Architecture layer assigned to this crate (`0..=5`).
pub const LAYER: u8 = 4;

/// Canonical crate identifier.
pub const CRATE_NAME: &str = "gndli-lua";

/// Direct internal workspace dependencies of `gndli-lua`.
pub const DIRECT_DEPS: &[&str] = &[
    gndli_core::CRATE_NAME,
    gndli_sleigh::CRATE_NAME,
    gndli_emu::CRATE_NAME,
    gndli_jit::CRATE_NAME,
    gndli_system::CRATE_NAME,
];

/// Return the crate package version string.
#[must_use]
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke_metadata_gndli_lua() {
        assert_eq!(CRATE_NAME, "gndli-lua");
        assert_eq!(LAYER, 4);
        assert!(!crate_version().is_empty());
        assert_eq!(DIRECT_DEPS.len(), 5);
    }
}

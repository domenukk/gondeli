// SPDX-License-Identifier: MIT OR Apache-2.0
//! Canonical hardened Lua sandbox builder ([`LuaSandbox::secure`]) for untrusted software analysis.

#![forbid(unsafe_code)]

use cit_lua::ExecutionMode;

use crate::runtime::{
    DEFAULT_MAX_FUEL, DEFAULT_MAX_MEMORY_BYTES, LuaConfig, LuaEngine, LuaError, LuaIoMode,
};
use crate::runtime_sandbox::reject_forbidden_namespaces;

/// Default per-callback Lua fuel cap in [`LuaSandbox::secure`] (`1_000_000` units).
pub const DEFAULT_SECURE_LUA_FUEL: u64 = DEFAULT_MAX_FUEL;

/// Maximum per-callback Lua fuel cap accepted by [`LuaSandbox::secure`] (`10_000_000` units).
pub const MAX_SECURE_LUA_FUEL: u64 = 10_000_000;

/// Default cumulative Lua arena memory cap in [`LuaSandbox::secure`] (`16 MiB`).
pub const DEFAULT_SECURE_LUA_MEMORY_BYTES: usize = DEFAULT_MAX_MEMORY_BYTES;

/// Maximum cumulative Lua arena memory cap accepted by [`LuaSandbox::secure`] (`64 MiB`).
pub const MAX_SECURE_LUA_MEMORY_BYTES: usize = 64 * 1024 * 1024;

/// Maximum Lua script byte length accepted by [`LuaSandbox::validate_source`] (`1 MiB`).
pub const MAX_SECURE_LUA_SOURCE_BYTES: usize = 1024 * 1024;

/// Byte prefix identifying compiled Lua bytecode chunks (`\x1bLua`), forbidden in safe mode.
const LUA_BYTECODE_PREFIX: u8 = 0x1b;

/// UTF-8 Byte Order Mark skipped before inspecting leading bytecode or shebang bytes.
const UTF8_BOM: &[u8] = &[0xEF, 0xBB, 0xBF];

/// Canonical fail-closed Lua sandbox policy for untrusted guest hooking and firmware testing.
///
/// Guarantees pure-interpreter execution (`enable_jit = false` and runtime verification of
/// [`ExecutionMode::Interpreter`]), bounded instruction/backedge fuel, bounded arena memory,
/// deterministic PRNG with host clocks stripped, and zero host filesystem or process I/O
/// (optional pure in-memory virtual filesystem when `memfs` is enabled).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LuaSandbox {
    max_fuel: u64,
    max_memory_bytes: usize,
    memfs: bool,
    deterministic: bool,
}

impl LuaSandbox {
    /// Construct the canonical hardened safe-mode Lua sandbox policy.
    #[must_use]
    pub const fn secure() -> Self {
        Self {
            max_fuel: DEFAULT_SECURE_LUA_FUEL,
            max_memory_bytes: DEFAULT_SECURE_LUA_MEMORY_BYTES,
            memfs: false,
            deterministic: true,
        }
    }

    /// Override the per-invocation fuel budget (`1..=MAX_SECURE_LUA_FUEL`).
    pub fn with_fuel(mut self, fuel: u64) -> Result<Self, LuaError> {
        if fuel == 0 || fuel > MAX_SECURE_LUA_FUEL {
            return Err(LuaError::InvalidConfig(format!(
                "secure Lua fuel {fuel} out of range 1..={MAX_SECURE_LUA_FUEL}"
            )));
        }
        self.max_fuel = fuel;
        Ok(self)
    }

    /// Override the cumulative VM arena memory budget (`1..=MAX_SECURE_LUA_MEMORY_BYTES`).
    pub fn with_memory_bytes(mut self, bytes: usize) -> Result<Self, LuaError> {
        if bytes == 0 || bytes > MAX_SECURE_LUA_MEMORY_BYTES {
            return Err(LuaError::InvalidConfig(format!(
                "secure Lua memory budget {bytes} out of range 1..={MAX_SECURE_LUA_MEMORY_BYTES}"
            )));
        }
        self.max_memory_bytes = bytes;
        Ok(self)
    }

    /// Enable or disable the pure in-memory virtual filesystem (`--lua-memfs`; zero host disk I/O).
    #[must_use]
    pub const fn with_memfs(mut self, enabled: bool) -> Self {
        self.memfs = enabled;
        self
    }

    /// Return the configured per-invocation fuel budget.
    #[must_use]
    pub const fn max_fuel(&self) -> u64 {
        self.max_fuel
    }

    /// Return the configured cumulative VM arena memory budget in bytes.
    #[must_use]
    pub const fn max_memory_bytes(&self) -> usize {
        self.max_memory_bytes
    }

    /// Return `true` when pure in-memory virtual filesystem access is enabled.
    #[must_use]
    pub const fn memfs(&self) -> bool {
        self.memfs
    }

    /// Validate untrusted Lua source text before loading it into a sandboxed engine.
    ///
    /// Rejects empty scripts, scripts exceeding [`MAX_SECURE_LUA_SOURCE_BYTES`], embedded NUL
    /// bytes, compiled Lua binary chunks (`\x1b`), and restricted internal namespaces (`boajit`,
    /// `luafl`, `cit`, `__cit`, `gndli_emu_bridge`).
    pub fn validate_source(source: &str) -> Result<(), LuaError> {
        if source.len() > MAX_SECURE_LUA_SOURCE_BYTES {
            return Err(LuaError::InvalidConfig(format!(
                "Lua script size {} exceeds safe-mode limit of {MAX_SECURE_LUA_SOURCE_BYTES} bytes",
                source.len()
            )));
        }
        if source.trim().is_empty() {
            return Err(LuaError::InvalidConfig(
                "Lua script must not be empty".to_string(),
            ));
        }
        let bytes = source.as_bytes();
        let after_bom = bytes.strip_prefix(UTF8_BOM).unwrap_or(bytes);
        let body = if after_bom.first() == Some(&b'#') {
            match after_bom.iter().position(|&b| b == b'\n') {
                Some(nl) => &after_bom[nl + 1..],
                None => &[],
            }
        } else {
            after_bom
        };
        if after_bom.first() == Some(&LUA_BYTECODE_PREFIX)
            || body.first() == Some(&LUA_BYTECODE_PREFIX)
        {
            return Err(LuaError::Compile(
                "binary Lua bytecode chunks are forbidden in safe mode".to_string(),
            ));
        }
        reject_forbidden_namespaces(source)
    }

    /// Convert this policy into a validated interpreter-only [`LuaConfig`].
    ///
    /// Fails closed when the `jit` Cargo feature is compiled into `gndli-lua`.
    pub fn into_config(self) -> Result<LuaConfig, LuaError> {
        if cfg!(feature = "jit") {
            return Err(LuaError::InvalidConfig(
                "LuaSandbox::secure forbids JIT codegen (`gndli-lua/jit` feature is enabled)"
                    .to_string(),
            ));
        }
        let cfg = LuaConfig {
            max_fuel: self.max_fuel,
            max_memory_bytes: self.max_memory_bytes,
            enable_jit: false,
            deterministic: self.deterministic,
            io_mode: if self.memfs {
                LuaIoMode::Memory
            } else {
                LuaIoMode::Sandboxed
            },
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Construct a hardened [`LuaEngine`] and verify at runtime that `cit-lua` is executing in
    /// [`ExecutionMode::Interpreter`] (zero JIT/RWX surface).
    pub fn build_engine(&self) -> Result<LuaEngine, LuaError> {
        let cfg = self.clone().into_config()?;
        let engine = LuaEngine::new(cfg)?;
        let mode = engine.execution_mode()?;
        if mode != ExecutionMode::Interpreter {
            return Err(LuaError::InvalidConfig(format!(
                "LuaSandbox::secure requires Interpreter mode (got {mode:?})"
            )));
        }
        Ok(engine)
    }
}

#[cfg(all(test, not(feature = "jit")))]
mod tests {
    use super::*;

    #[test]
    fn secure_sandbox_blocks_host_escapes_string_tricks_and_loops() {
        let sb = LuaSandbox::secure().with_fuel(5_000).unwrap();
        let engine = sb.build_engine().unwrap();
        assert_eq!(engine.execution_mode().unwrap(), ExecutionMode::Interpreter);

        // Dangerous globals must be absent.
        for expr in [
            "os == nil",
            "io == nil",
            "package == nil",
            "debug == nil",
            "loadfile == nil",
            "dofile == nil",
            "load == nil",
            "require == nil",
            "collectgarbage == nil",
            "string.dump == nil",
        ] {
            let val: bool = engine.eval_as(expr).expect(expr);
            assert!(val, "expected `{expr}` to be true in LuaSandbox::secure()");
        }

        // Direct escape calls fail closed.
        for payload in [
            "os.execute('id')",
            "io.open('/etc/passwd', 'r')",
            "package.loadlib('libc.so.6', 'system')",
            "debug.getinfo(1)",
            "boajit.crc32('abc')",
            "boajit['crc32']('abc')",
            "(boajit).crc32('abc')",
            "luafl.seed(1)",
            "cit.version()",
            "__cit.version()",
            "local s = \"a\\z\n\" ; boajit.crc32('x')",
            "local s = \"a\\\n\rb\" ; boajit.crc32('x')",
            "local s = \"a\\\r\nb\" ; cit.version()",
            "\x1bLuaQ",
        ] {
            assert!(
                LuaSandbox::validate_source(payload).is_err() || engine.exec(payload).is_err(),
                "expected payload to be rejected: {payload:?}"
            );
        }

        // Infinite loop terminates deterministically via fuel cap.
        let loop_err = engine
            .exec("while true do end")
            .expect_err("infinite loop must hit fuel limit");
        assert!(
            matches!(loop_err, LuaError::FuelExhausted { .. }),
            "expected FuelExhausted, got {loop_err:?}"
        );
    }

    #[test]
    fn secure_sandbox_memfs_isolates_io_and_strips_host_os_env() {
        let sb = LuaSandbox::secure().with_memfs(true);
        let engine = sb.build_engine().unwrap();
        assert_eq!(engine.execution_mode().unwrap(), ExecutionMode::Interpreter);

        for expr in [
            "debug == nil",
            "os.execute == nil",
            "os.exit == nil",
            "os.getenv == nil",
            "os.setlocale == nil",
            "io.popen == nil",
            "package.loadlib == nil",
            "string.dump == nil",
        ] {
            let val: bool = engine.eval_as(expr).expect(expr);
            assert!(val, "expected `{expr}` to be true in memfs safe mode");
        }

        // Reading host `/etc/passwd` inside memfs must return nil (does not exist in memfs).
        let opened: bool = engine
            .eval_as("io.open('/etc/passwd', 'r') == nil")
            .expect("memfs open check");
        assert!(opened, "host /etc/passwd must not be readable in memfs");

        // Writing and reading an in-memory file works cleanly with zero host writes.
        let roundtrip: String = engine
            .eval_as(
                "local f = assert(io.open('mem_note.txt', 'w'))\n\
                 f:write('safe-memfs')\n\
                 f:close()\n\
                 local r = assert(io.open('mem_note.txt', 'r'))\n\
                 local txt = r:read('a')\n\
                 r:close()\n\
                 return txt",
            )
            .expect("memfs roundtrip");
        assert_eq!(roundtrip, "safe-memfs");
    }
}

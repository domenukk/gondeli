//! Error types for the `gndli-jit` multi-tier JIT compiler and runtime.

use thiserror::Error;

/// Unified error type returned by `gndli-jit` compilation, runtime, and execution APIs.
#[derive(Debug, Error)]
pub enum JitError {
    /// A basic block cannot be lowered by the selected JIT tier.
    #[error("unsupported block at {pc:#x}: {reason}")]
    UnsupportedBlock {
        /// Entry address of the rejected block.
        pc: u64,
        /// Human-readable reason the block was declined.
        reason: &'static str,
    },
    /// A basic block failed structural or invariant validation prior to codegen.
    #[error("invalid block at {pc:#x}: {detail}")]
    InvalidBlock {
        /// Entry address of the malformed block.
        pc: u64,
        /// Validation failure detail.
        detail: String,
    },
    /// Backend compilation failed for a specific tier.
    #[error("{tier} compilation failed at {pc:#x}: {detail}")]
    CompileFailed {
        /// Tier identifier (`"tier1"`, `"tier2"`, or `"wasm"`).
        tier: &'static str,
        /// Entry address of the block being compiled.
        pc: u64,
        /// Backend failure detail.
        detail: String,
    },
    /// Executable-memory arena allocation or configuration failed.
    #[error("jit arena error: {0}")]
    Arena(String),
    /// Live branch chaining, unchaining, or hook-site patching failed.
    #[error("jit chaining error: {0}")]
    Chain(String),
    /// Signal-safe host PC map operation failed.
    #[error("jit pc-map error: {0}")]
    PcMap(String),
    /// Forward-edge CFI code pointer table operation failed.
    #[error("jit code-pointer-table error: {0}")]
    Cpt(String),
    /// Machine-code relocation patching failed.
    #[error("jit relocation error: {0}")]
    Reloc(String),
    /// WebAssembly 2.0 module construction failed.
    #[error("wasm jit build error: {0}")]
    WasmBuild(String),
    /// Underlying emulator returned an error.
    #[error("emulator error: {0}")]
    Emulator(String),
    /// Lifter or decoder returned an error.
    #[error("lift error: {0}")]
    Lift(String),
    /// Invalid [`crate::JitConfig`] parameter.
    #[error("invalid jit config: {0}")]
    Config(String),
    /// Reading `/proc/self/maps` or verifying W^X failed.
    #[error("w^x audit error: {0}")]
    RwxAudit(String),
    /// Code cache remained above capacity after attempting a flush.
    #[error("jit code cache exhausted (occupancy {occupancy_bps} bps)")]
    CacheFull {
        /// Arena occupancy in basis points (`0..=10_000`).
        occupancy_bps: u32,
    },
    /// Internal runtime panic or invariant error caught at the JIT boundary.
    #[error("jit internal error: {0}")]
    Internal(String),
}

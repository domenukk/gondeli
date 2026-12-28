//! Layer 1 P-Code lifter, content-addressed persistent lift cache, and CFG recovery.
//!
//! `gndli-lift` is strictly deterministic (`BTreeMap`/`BTreeSet` only), forbids `unsafe` code,
//! and compiles unconditionally on `wasm32-unknown-unknown` (with host file-backed
//! [`PackedShardCache`] gated behind `#[cfg(not(target_arch = "wasm32"))]`).

#![forbid(unsafe_code)]

pub mod cache;
pub mod cfg;
pub mod error;
pub mod flow;
pub mod lifter;
pub mod model;
pub mod packed_cache;

pub use cache::{LiftCache, LruLiftCache, NullLiftCache};
pub use cfg::{
    compute_function_sig, lift_function, lift_function_with_stop, lift_program_functions,
    resolve_entry_context,
};
pub use error::LiftError;
pub use flow::{
    AnalyzedEdge, FlowAnalysis, analyze_instruction_flow, apply_context_paints, is_trap_userop,
    map_target_address, normalize_arm_interwork, tmode_mask_and_value,
};
pub use lifter::{Lifter, apply_callfixups, apply_callotherfixups};
pub use model::{
    BasicBlock, BlockKey, CfgEdge, CfgEdgeKind, LiftConfig, LiftDiagnostic, LiftDiagnosticKind,
    LiftKey, LiftStats, LiftedFunction, LiftedInst,
};
#[cfg(not(target_arch = "wasm32"))]
pub use packed_cache::PackedShardCache;
pub use packed_cache::{
    CachedShardBlock, DEFAULT_SHARD_COUNT, MAX_PACKED_SHARD_BYTES, MAX_SHARD_COUNT,
    PACKED_SHARD_HEADER_LEN, PACKED_SHARD_MAGIC, PACKED_SHARD_TAG_LEN, PACKED_SHARD_VERSION,
    decode_packed_shard, encode_packed_shard, shard_index_for_addr,
};

/// Architecture layer assigned to this crate (`0..=5`).
pub const LAYER: u8 = 1;

/// Canonical crate identifier.
pub const CRATE_NAME: &str = "gndli-lift";

/// Direct internal workspace dependencies of `gndli-lift`.
pub const DIRECT_DEPS: &[&str] = &["gndli-core", "gndli-loader", "gndli-sleigh"];

/// Return the crate package version string.
#[must_use]
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

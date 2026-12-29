//! Layer 5 WebAssembly workbench library and zero-glue linear-memory ABI.
//!
//! `gndli-web` compiles cleanly on both native hosts (as an `rlib`) and
//! `wasm32-unknown-unknown` (as a zero-import `cdylib`). All `unsafe` code is strictly
//! confined to [`abi`]; the workbench engine ([`engine`]), formatting helpers ([`mod@format`]),
//! JIT bridge (`jit_bridge`), full-system handlers (`sys`), binary probe (`probe`),
//! RPC handlers (`ops`, `ops_edit`, `emu`), and error types ([`error`]) enforce
//! `#![forbid(unsafe_code)]`.

pub mod abi;
mod emu;
pub mod engine;
pub mod error;
pub mod format;
mod jit_bridge;
mod ops;
mod ops_edit;
mod probe;
mod rpc_types;
mod sys;
mod sys_board;
mod sys_types;
mod world;
mod world_types;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_sys_jit;
#[cfg(test)]
mod tests_world;

pub use abi::MAX_WASM_ALLOC;
pub use engine::{
    DEFAULT_DISASM_COUNT, DEFAULT_LIFT_CACHE_CAPACITY, DEFAULT_PAGE_LIMIT, MAX_DISASM_COUNT,
    MAX_FACT_FUNCTIONS, MAX_INPUT_BYTES, MAX_PAGE_LIMIT, MAX_QUERY_RESULTS, Workbench,
};
pub use error::WebError;
pub use format::{FormattedMidFunc, MidBlockSummary};
pub use rpc_types::{
    AddrInput, LoadBinaryResponse, LoadDiagnosticDto, LoadIsaResponse, PolicyDto, ProbeHintDto,
    ProbeResponse, QueryAtomDto,
};

/// Architecture layer assigned to this crate (`0..=5`).
pub const LAYER: u8 = 5;

/// Canonical crate identifier.
pub const CRATE_NAME: &str = "gndli-web";

/// Direct internal workspace dependencies of `gndli-web`.
pub const DIRECT_DEPS: &[&str] = &[
    gndli_core::CRATE_NAME,
    gndli_loader::CRATE_NAME,
    gndli_sleigh::CRATE_NAME,
    gndli_lift::CRATE_NAME,
    gndli_ir::CRATE_NAME,
    gndli_decomp::CRATE_NAME,
    gndli_emu::CRATE_NAME,
    gndli_jit::CRATE_NAME,
    gndli_system::CRATE_NAME,
    gndli_query::CRATE_NAME,
];

/// Return the crate package version string.
#[must_use]
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

//! Error types for `gndli-decomp`.

use gndli_core::{Address, BlockId, ProgramError};
use gndli_ir::IrError;
use gndli_lift::LiftError;
use gndli_sleigh::SleighError;
use thiserror::Error;

/// Errors returned by the decompilation pipeline, structurer, or exporter.
#[derive(Debug, Error)]
pub enum DecompError {
    /// Underlying `ProgramDb` / memory image error.
    #[error("program database error: {0}")]
    Program(#[from] ProgramError),

    /// Underlying SLEIGH decoding or specification error.
    #[error("sleigh error: {0}")]
    Sleigh(#[from] SleighError),

    /// Underlying P-Code lifting error.
    #[error("lift error: {0}")]
    Lift(#[from] LiftError),

    /// Underlying `gndli-ir` error.
    #[error("IR error: {0}")]
    Ir(#[from] IrError),

    /// Malformed or empty CFG passed to the mirror or structurer.
    #[error("invalid CFG for function at {entry}: {detail}")]
    InvalidCfg {
        /// Function entry address.
        entry: Address,
        /// Human-readable reason.
        detail: String,
    },

    /// Referenced block identifier was not found in the function or mirror.
    #[error("missing block {0}")]
    MissingBlock(BlockId),

    /// Structuring exceeded a configured safety budget without converging.
    #[error("structuring budget exhausted at {entry}: {detail}")]
    BudgetExhausted {
        /// Function entry address.
        entry: Address,
        /// Human-readable reason.
        detail: String,
    },

    /// Invalid configuration or budget parameter.
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    /// Type resolution or cycle error during C11 TU export.
    #[error("export error: {0}")]
    Export(String),

    /// Requested function was not found in the program view.
    #[error("function not found: {0}")]
    FunctionNotFound(String),
}

//! Typed errors for the `gndli-web` workbench engine.

#![forbid(unsafe_code)]

use thiserror::Error;

/// Errors returned by [`crate::Workbench`] operations before JSON envelope serialization.
#[derive(Debug, Error)]
pub enum WebError {
    /// No binary program is currently loaded in the workbench.
    #[error("no binary loaded; load a binary first")]
    NoBinaryLoaded,

    /// No compiled SLEIGH ISA specification is currently loaded.
    #[error("no ISA loaded; load a .gisa specification first")]
    NoIsaLoaded,

    /// Emulator operation requested before an emulator instance was created.
    #[error("no active emulator; call emu_run or emu_step first")]
    NoEmulator,

    /// Full-system operation requested before a machine was booted.
    #[error("no active system machine; call sys_boot first")]
    NoSysMachine,

    /// World operation requested before a world was instantiated.
    #[error("no active world; call world_from_spec first")]
    NoWorld,

    /// TTD seek operation requested without an active TTD session.
    #[error("no active TTD session; run with record_ttd=true first")]
    NoTtdSession,

    /// Input request payload or JSON failed validation.
    #[error("invalid request: {0}")]
    InvalidRequest(String),

    /// Input parameter was missing or had an unexpected value/type.
    #[error("invalid parameter `{name}`: {reason}")]
    InvalidParam {
        /// Parameter field name.
        name: &'static str,
        /// Concise explanation of why the value was rejected.
        reason: String,
    },

    /// Requested operation name is not recognized by the RPC dispatcher.
    #[error("unknown operation: `{0}`")]
    UnknownOp(String),

    /// Input buffer exceeded the configured byte ceiling.
    #[error("input exceeds maximum allowed size ({len} > {max} bytes)")]
    InputTooLarge {
        /// Supplied byte length.
        len: usize,
        /// Permitted maximum byte length.
        max: usize,
    },

    /// Requested function, symbol, or address could not be resolved.
    #[error("not found: {0}")]
    NotFound(String),

    /// Error propagated from `gndli-core`.
    #[error("program db error: {0}")]
    Core(#[from] gndli_core::ProgramError),

    /// Error propagated from `gndli-loader`.
    #[error("loader error: {0}")]
    Loader(#[from] gndli_loader::LoaderError),

    /// Error propagated from `gndli-sleigh`.
    #[error("sleigh error: {0}")]
    Sleigh(#[from] gndli_sleigh::SleighError),

    /// Error propagated from `gndli-lift`.
    #[error("lift error: {0}")]
    Lift(#[from] gndli_lift::LiftError),

    /// Error propagated from `gndli-ir`.
    #[error("ir error: {0}")]
    Ir(#[from] gndli_ir::IrError),

    /// Error propagated from `gndli-decomp`.
    #[error("decompiler error: {0}")]
    Decomp(#[from] gndli_decomp::DecompError),

    /// Error propagated from `gndli-emu`.
    #[error("emulator error: {0}")]
    Emu(#[from] gndli_emu::EmuError),

    /// Error propagated from `gndli-jit`.
    #[error("jit error: {0}")]
    Jit(#[from] gndli_jit::JitError),

    /// Error propagated from `gndli-system`.
    #[error("system emulator error: {0}")]
    Sys(#[from] gndli_system::SysError),

    /// Error propagated from `gndli-query`.
    #[error("query error: {0}")]
    Query(#[from] gndli_query::QueryError),

    /// Error serializing or deserializing JSON payloads.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
}

impl WebError {
    /// Construct an [`Self::InvalidParam`] error concisely.
    #[must_use]
    pub fn invalid_param(name: &'static str, reason: impl Into<String>) -> Self {
        Self::InvalidParam {
            name,
            reason: reason.into(),
        }
    }
}

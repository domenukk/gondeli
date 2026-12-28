//! Typed error definitions for `gndli-lift`.

use gndli_core::{Address, BlockId, ProgramError};
use gndli_sleigh::SleighError;
use thiserror::Error;

/// Errors produced by `gndli-lift` caching, decoding, lifting, and CFG validation.
#[derive(Debug, Error)]
pub enum LiftError {
    /// Attempted to lift or read bytes from an unmapped or non-zero-filled uninitialized address.
    #[error("unmapped address {0}")]
    Unmapped(Address),

    /// Address arithmetic overflowed `u64` while computing an instruction or block boundary.
    #[error("address overflow at {addr} (+ {delta:#x})")]
    AddressOverflow {
        /// Base address where the overflow occurred.
        addr: Address,
        /// Byte offset delta that could not be added without overflow.
        delta: u64,
    },

    /// Underlying `gndli-sleigh` decoder failed.
    #[error("decode failed at {addr}: {source}")]
    Decode {
        /// Address passed to the decoder.
        addr: Address,
        /// Underlying decoder error.
        #[source]
        source: SleighError,
    },

    /// Underlying `gndli-core` operation failed.
    #[error("program database error: {0}")]
    Program(#[from] ProgramError),

    /// Underlying `gndli-sleigh` metadata or context error.
    #[error("SLEIGH error: {0}")]
    Sleigh(#[from] SleighError),

    /// Host filesystem or stream I/O error (e.g., reading or writing a persistent lift cache).
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Serialization error while encoding lift cache state.
    #[error("cache serialization error: {0}")]
    Serialize(String),

    /// Corrupt, truncated, unsupported-version, or tampered persistent lift cache payload.
    #[error("corrupt lift cache: {0}")]
    CorruptCache(String),

    /// Block identifier space exhausted (`u64::MAX` reached).
    #[error("block identifier overflow")]
    BlockIdOverflow,

    /// A [`crate::LiftedFunction`] or [`crate::BasicBlock`] violated a `CONTRACT_W1` §4.2 invariant.
    #[error("CFG invariant violation in {block}: {detail}")]
    InvalidCfg {
        /// Identifier of the offending block (or `BlockId(0)` for function-level errors).
        block: BlockId,
        /// Human-readable description of the violated invariant.
        detail: String,
    },
}

//! Typed errors for SLEIGH compilation, metadata parsing, decoding, and caching.

use gndli_core::{Address, AddressSpaceId};
use thiserror::Error;

/// Errors produced by `gndli-sleigh` operations.
#[derive(Debug, Error)]
pub enum SleighError {
    /// Failed to compile a SLEIGH specification from source.
    #[error("SLEIGH compile error: {0}")]
    Compile(String),

    /// Failed to locate a root or included specification file.
    #[error("missing SLEIGH source file `{0}`")]
    MissingSource(String),

    /// Host filesystem or stream I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Malformed or unsupported XML metadata (`.ldefs`, `.pspec`, `.cspec`).
    #[error("XML metadata error ({kind}): {message}")]
    Xml {
        /// Metadata kind (`ldefs`, `pspec`, or `cspec`).
        kind: &'static str,
        /// Human-readable error detail.
        message: String,
    },

    /// Requested language ID was not found in the registry.
    #[error("unknown SLEIGH language `{0}`")]
    UnknownLanguage(String),

    /// Requested compiler specification ID was not found on the language.
    #[error("unknown compiler spec `{compiler}` for language `{language}`")]
    UnknownCompiler {
        /// Language identifier.
        language: String,
        /// Compiler identifier.
        compiler: String,
    },

    /// Referenced context field does not exist in this specification.
    #[error("unknown context field `{0}`")]
    UnknownContextField(String),

    /// Context field definition or value is out of bounds.
    #[error("invalid context field `{name}`: {reason}")]
    InvalidContextField {
        /// Field name.
        name: String,
        /// Reason the field or value is invalid.
        reason: String,
    },

    /// Specification's context register exceeds `ContextState`'s 16-byte capacity.
    #[error("context register size {actual} bytes exceeds maximum {max} bytes")]
    ContextTooWide {
        /// Declared context register size in bytes.
        actual: usize,
        /// Maximum supported size in bytes.
        max: usize,
    },

    /// No instruction matched at the given address (including truncated bytes).
    #[error("no matching instruction at {addr} ({available} byte(s) available)")]
    NoMatch {
        /// Decode address.
        addr: Address,
        /// Number of input bytes provided.
        available: usize,
    },

    /// Input ended before the instruction's delay slot could be decoded.
    #[error("incomplete delay slot at {addr}: {detail}")]
    IncompleteDelaySlot {
        /// Decode address.
        addr: Address,
        /// Detail from the decoder backend.
        detail: String,
    },

    /// Backend failed while decoding or rendering an instruction.
    #[error("decode error at {addr}: {detail}")]
    Decode {
        /// Decode address.
        addr: Address,
        /// Backend error message.
        detail: String,
    },

    /// Backend failed while lowering instruction semantics to flat P-Code.
    #[error("p-code emission error at {addr}: {detail}")]
    PcodeEmit {
        /// Decode address.
        addr: Address,
        /// Backend error message.
        detail: String,
    },

    /// Decoded output violated a `CONTRACT_W1` invariant.
    #[error("invariant violation at {addr}: {detail}")]
    InvariantViolation {
        /// Decode address.
        addr: Address,
        /// Description of the violated invariant.
        detail: String,
    },

    /// Referenced an unknown or out-of-range address space identifier.
    #[error("unknown address space {0}")]
    UnknownSpace(AddressSpaceId),

    /// Referenced an unknown `CALLOTHER` userop identifier.
    #[error("unknown userop id {0}")]
    UnknownUserOp(u32),

    /// Serialization or deserialization error on a cached compiled ISA.
    #[error("cache error: {0}")]
    Cache(String),

    /// Unsupported or mismatched backend tag in a serialized compiled ISA.
    #[error("unsupported backend `{0}`")]
    UnsupportedBackend(String),

    /// Specification uses a feature outside Wave 1 numeric limits (e.g. >65535 spaces).
    #[error("unsupported specification property: {0}")]
    UnsupportedSpec(String),

    /// Malformed, truncated, oversized, or unsupported `.sla` v4 binary stream.
    #[error("SLA v4 format error: {0}")]
    SlaFormat(String),

    /// Instruction template executed a `crossbuild` (VLIW sibling-packet) directive.
    #[error("crossbuild (VLIW packet) operation at {addr} is not supported at decode time")]
    CrossbuildUnsupported {
        /// Decode address.
        addr: Address,
    },
}

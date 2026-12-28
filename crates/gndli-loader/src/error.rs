//! Typed error definitions for `gndli-loader`.

use gndli_core::{AddrRange, Address, ProgramError};

use crate::recipe::BinaryFormat;

/// Errors returned while sniffing, validating, or loading a binary into [`gndli_core::ProgramDb`].
#[derive(Debug, thiserror::Error)]
pub enum LoaderError {
    /// Input buffer was empty.
    #[error("input binary is empty")]
    EmptyInput,

    /// Container format could not be identified or is not supported for automatic loading.
    #[error("unsupported or unrecognized binary format ({format}): {reason}")]
    UnsupportedFormat {
        /// Detected or requested format.
        format: BinaryFormat,
        /// Explanation or hint (e.g., pass explicit architecture via `LoadOptions` / `load_raw`).
        reason: String,
    },

    /// Container architecture or endianness is not supported or could not be determined.
    #[error("unsupported architecture: {reason}")]
    UnsupportedArch {
        /// Description of the unsupported or missing architecture.
        reason: String,
    },

    /// Failed to parse container headers or tables.
    #[error("failed to parse {format} container: {reason}")]
    Parse {
        /// Container format being parsed.
        format: BinaryFormat,
        /// Parser failure message.
        reason: String,
    },

    /// A segment violated container invariants (e.g., `p_filesz > p_memsz`).
    #[error("malformed segment `{name}`: {reason}")]
    MalformedSegment {
        /// Segment or section name.
        name: String,
        /// Explanation of the violation.
        reason: String,
    },

    /// A segment's file backing extends past the end of the input buffer.
    #[error(
        "truncated segment `{name}`: file range [{offset:#x}, {end:#x}) exceeds input length {input_len:#x}"
    )]
    TruncatedSegment {
        /// Segment or section name.
        name: String,
        /// Start offset in the file.
        offset: u64,
        /// Exclusive end offset in the file.
        end: u64,
        /// Total input buffer length in bytes.
        input_len: u64,
    },

    /// Two loadable segments overlapped in virtual address space.
    #[error(
        "overlapping segment `{name}` ({range}) conflicts with `{existing}` ({existing_range})"
    )]
    OverlappingSegment {
        /// Incoming segment name.
        name: String,
        /// Incoming virtual range.
        range: AddrRange,
        /// Conflicting segment name.
        existing: String,
        /// Conflicting virtual range.
        existing_range: AddrRange,
    },

    /// Virtual or file address arithmetic overflowed or underflowed `u64`.
    #[error("address arithmetic overflow while {context}")]
    AddressOverflow {
        /// Operation that overflowed (e.g., rebasing or computing `vaddr + memsz`).
        context: String,
    },

    /// An unsupported or out-of-range relocation was encountered while `strict_relocs` was enabled.
    #[error("unsupported relocation `{kind}` at {addr}: {reason}")]
    UnsupportedRelocation {
        /// Relocation address.
        addr: Address,
        /// Format-specific relocation kind string.
        kind: String,
        /// Explanation of why the relocation failed.
        reason: String,
    },

    /// Target address space could not be resolved or is incompatible with the requested load.
    #[error("invalid target load configuration: {reason}")]
    InvalidConfig {
        /// Explanation of the configuration mismatch.
        reason: String,
    },

    /// UPX archive uses a compression method not supported by the pure-Rust unpacker.
    #[error("unsupported UPX compression method {0}")]
    UnsupportedUpxMethod(u8),

    /// Failed to parse, decompress, unfilter, or verify a UPX-packed binary.
    #[error("UPX unpack failed: {0}")]
    UpxUnpack(String),

    /// Failed to parse or checksum-verify an Intel HEX or Motorola S-Record line.
    #[error("invalid {kind} record at line {line}: {reason}")]
    HexRecord {
        /// Record format label (`"Intel HEX"` or `"S-Record"`).
        kind: &'static str,
        /// 1-based input line number.
        line: usize,
        /// Human-readable reason for failure.
        reason: String,
    },

    /// Failed to parse or import a Windows PDB symbol/type stream.
    #[error("PDB load failed: {0}")]
    Pdb(String),

    /// Failed to parse or import a C header (`.h`) or Ghidra type archive (`.gdt`).
    #[error("type archive import failed: {0}")]
    TypeArchive(String),

    /// Failed to validate or apply an on-disk or in-memory binary patch.
    #[error("binary patch failed: {0}")]
    Patch(String),

    /// Failed to encode or apply an `IPS` or `BPS1` delta patch.
    #[error("delta patch failed: {0}")]
    Delta(String),

    /// Failed to decode or validate a payload transformation stage.
    #[error("payload transform failed: {0}")]
    Transform(String),

    /// Failed to parse language-specific metadata (e.g., Go `.gopclntab`).
    #[error("language seeder failed: {0}")]
    Seeder(String),

    /// Error propagated from [`gndli_core::ProgramDb`] or [`gndli_core::ProgramTx`].
    #[error("program database error: {0}")]
    Program(#[from] ProgramError),

    /// Host filesystem error while reading a binary image (non-`wasm32` only).
    #[cfg(not(target_arch = "wasm32"))]
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

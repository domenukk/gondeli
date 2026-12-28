//! Typed error definitions for `gndli-core`.

use alloc::string::String;

use crate::id::{AddrRange, Address, AddressSpaceId, Confidence, TypeId};

/// Errors produced by `gndli-core` identifiers, memory, types, WAL, and `ProgramDb`.
#[derive(Debug, thiserror::Error)]
pub enum ProgramError {
    /// An [`AddrRange`] had `start > end`.
    #[error("invalid address range in {space}: start {start:#x} > end {end:#x}")]
    InvalidRange {
        /// Space of the invalid range.
        space: AddressSpaceId,
        /// Start offset.
        start: u64,
        /// End offset.
        end: u64,
    },

    /// Address arithmetic overflowed `u64`.
    #[error("address overflow in {space}: {offset:#x} + {len:#x}")]
    AddressOverflow {
        /// Space where overflow occurred.
        space: AddressSpaceId,
        /// Base offset.
        offset: u64,
        /// Length or delta added.
        len: u64,
    },

    /// A [`crate::Varnode`] had a zero byte size.
    #[error("invalid varnode size {size} at {space}:{offset:#x} (must be > 0)")]
    InvalidVarnodeSize {
        /// Space of the varnode.
        space: AddressSpaceId,
        /// Byte offset of the varnode.
        offset: u64,
        /// Invalid size in bytes.
        size: u32,
    },

    /// A [`Confidence`] score exceeded [`Confidence::MAX_BPS`].
    #[error("invalid confidence {0} (must be in 0..={max})", max = Confidence::MAX_BPS)]
    InvalidConfidence(u16),

    /// An address space declared `wordsize == 0`.
    #[error("invalid wordsize {wordsize} for address space {space} (must be >= 1)")]
    InvalidSpaceWordsize {
        /// Space identifier.
        space: AddressSpaceId,
        /// Invalid wordsize.
        wordsize: u32,
    },

    /// An address space declared `addr_bytes` outside `1..=8`.
    #[error("invalid addr_bytes {addr_bytes} for address space {space} (must be in 1..=8)")]
    InvalidSpaceAddrBytes {
        /// Space identifier.
        space: AddressSpaceId,
        /// Invalid address width in bytes.
        addr_bytes: u8,
    },

    /// An address space name was empty.
    #[error("address space {0} must have a non-empty name")]
    EmptySpaceName(AddressSpaceId),

    /// Referenced an address space not registered in `ProgramDb`.
    #[error("unknown address space {0}")]
    UnknownSpace(AddressSpaceId),

    /// Attempted to register an address space whose ID already exists.
    #[error("duplicate address space id {0}")]
    DuplicateSpace(AddressSpaceId),

    /// Attempted to register an address space whose name already exists.
    #[error("duplicate address space name `{0}`")]
    DuplicateSpaceName(String),

    /// A memory segment violated structural invariants.
    #[error("invalid segment `{name}`: {reason}")]
    InvalidSegment {
        /// Segment name.
        name: String,
        /// Explanation of the invariant failure.
        reason: String,
    },

    /// A memory segment overlapped an existing segment in the same space.
    #[error("segment `{name}` ({range}) overlaps existing `{existing_name}` ({existing_range})")]
    OverlappingSegment {
        /// Incoming segment name.
        name: String,
        /// Incoming segment range.
        range: AddrRange,
        /// Conflicting existing segment name.
        existing_name: String,
        /// Conflicting existing segment range.
        existing_range: AddrRange,
    },

    /// Attempted to read unmapped or non-zero-filled uninitialized memory.
    #[error("unmapped or uninitialized memory at {0}")]
    Unmapped(Address),

    /// An entity references a target ID or address space that does not exist.
    #[error("dangling reference: {referrer} references missing {target}")]
    DanglingReference {
        /// Human-readable description of the referencing entity.
        referrer: String,
        /// Human-readable description of the missing target.
        target: String,
    },

    /// Attempted to delete an entity still referenced by another entity.
    #[error("cannot remove {target}: still referenced by {referrer}")]
    InUse {
        /// Human-readable description of the target being removed.
        target: String,
        /// Human-readable description of a live referrer.
        referrer: String,
    },

    /// Requested entity identifier was not found.
    #[error("{kind} {id} not found")]
    NotFound {
        /// Entity category name.
        kind: &'static str,
        /// Numeric identifier or description.
        id: String,
    },

    /// A [`crate::TypeDef`] violated structural or width invariants.
    #[error("invalid type definition: {reason}")]
    InvalidType {
        /// Explanation of the violation.
        reason: String,
    },

    /// A cyclic dependency was encountered where a finite acyclic chain is required.
    #[error("type cycle involving {id}: {detail}")]
    TypeCycle {
        /// Type identifier involved in the cycle.
        id: TypeId,
        /// Explanation of the cycle.
        detail: String,
    },

    /// A layout operation required a sized type, but the target type is incomplete.
    #[error("incomplete type {0} has no known size")]
    IncompleteType(TypeId),

    /// Attempted to define a struct or union against an incompatible slot.
    #[error("invalid definition for {id}: {reason}")]
    InvalidStructDefinition {
        /// Target type identifier.
        id: TypeId,
        /// Explanation of the mismatch.
        reason: String,
    },

    /// Revision sequence number overflowed `u64`.
    #[error("revision sequence overflow")]
    SequenceOverflow,

    /// Serialization or deserialization error while encoding WAL or snapshot data.
    #[error("WAL codec error: {0}")]
    WalCodec(String),

    /// Corrupt WAL frame header, unsupported version, or checksum mismatch.
    #[error("WAL corruption at byte offset {offset}: {reason}")]
    WalCorruption {
        /// Byte offset where corruption was detected.
        offset: u64,
        /// Description of the failure.
        reason: String,
    },

    /// Truncated WAL frame at the end of a stream or file.
    #[error("truncated WAL at offset {offset}: expected at least {expected} bytes, got {actual}")]
    WalTruncated {
        /// Byte offset where truncation occurred.
        offset: u64,
        /// Minimum expected remaining bytes.
        expected: u64,
        /// Actual remaining bytes available.
        actual: u64,
    },

    /// Replayed WAL record sequence number did not match the expected next sequence.
    #[error("WAL sequence mismatch: expected {expected}, got {actual}")]
    WalSequenceMismatch {
        /// Expected sequence number.
        expected: u64,
        /// Recorded sequence number.
        actual: u64,
    },

    /// Replayed WAL record parent digest did not match the current head digest.
    #[error("WAL parent digest mismatch at revision {seq}")]
    WalParentDigestMismatch {
        /// Sequence number of the mismatched record.
        seq: u64,
        /// Expected parent digest.
        expected: [u8; 32],
        /// Recorded parent digest.
        actual: [u8; 32],
    },

    /// Replayed WAL record post-state digest did not match the recomputed snapshot digest.
    #[error("WAL digest mismatch at revision {seq}")]
    WalDigestMismatch {
        /// Sequence number of the mismatched record.
        seq: u64,
        /// Recomputed snapshot digest.
        expected: [u8; 32],
        /// Recorded post-state digest.
        actual: [u8; 32],
    },

    /// An [`crate::MmuMode`] exceeded `0..16`.
    #[error("invalid MMU mode {0} (must be < {max})", max = crate::modes::NB_MMU_MODES)]
    InvalidMmuMode(u8),

    /// An [`crate::AlignedVpn`] was not 4 KiB-aligned.
    #[error("unaligned virtual page address {0:#x} (low 12 bits must be zero)")]
    UnalignedVpn(u64),

    /// An [`crate::AlignLog2`] exponent exceeded `63`.
    #[error("invalid alignment log2 {0} (must be <= 63)")]
    InvalidAlignLog2(u8),

    /// An [`crate::AnalysisPolicy`] or [`crate::DecompilePolicy`] flag or merge was invalid.
    #[error("invalid analysis policy: {0}")]
    InvalidPolicy(String),

    /// An operation was rejected by the active [`crate::AnalysisPolicy`].
    #[error("operation denied by analysis policy: {0}")]
    PolicyDenied(String),

    /// A [`crate::LoaderFixupRequest`] or [`crate::SpecFixupRequest`] failed validation.
    #[error("invalid fixup request: {0}")]
    InvalidFixup(String),

    /// A [`crate::TargetId`] violated naming or path-safety invariants.
    #[error("invalid target id `{0}`")]
    InvalidTargetId(String),

    /// A [`crate::SocTopology`] violated structural or referential invariants.
    #[error("invalid SoC topology: {0}")]
    InvalidTopology(String),

    /// Underlying I/O error from a persistent WAL sink.
    #[cfg(feature = "std")]
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

//! Layer 0 core SSOT `ProgramDb`, types, symbols, provenance, and WAL primitives.
//!
//! `gndli-core` is strictly deterministic, uses zero `unsafe` code, supports
//! `#![no_std]` + `alloc` (disable the default `std` feature), and compiles
//! unconditionally on `wasm32-unknown-unknown` (with [`FileWal`] gated to
//! `std` non-`wasm32` targets).

#![forbid(unsafe_code)]
#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

pub mod bytes;
pub mod codec;
pub mod db;
pub mod elf_auxv;
pub mod entities;
pub mod error;
pub mod fast_map;
pub mod fixup;
pub mod id;
pub mod isa_profile;
pub mod memory;
pub mod modes;
pub mod pattern;
pub mod policy;
pub mod snapshot;
pub mod soc;
pub mod tx;
pub mod types;
pub mod wal;

#[cfg(all(test, feature = "std"))]
mod tests;

pub use bytes::{
    align_up_saturating, read_u16_be, read_u16_le, read_u32_be, read_u32_le, read_u64_be,
    read_u64_le, write_u16_be, write_u16_le, write_u32_be, write_u32_le, write_u64_be,
    write_u64_le,
};
pub use codec::{CodecError, decode_hex, decode_hex_bounded, encode_hex, parse_arch, parse_endian};
pub use db::{ProgramDb, ProgramView};
pub use elf_auxv::{AuxvPair, ElfAuxvInfo, ElfProgramHeader};
pub use entities::{
    Annotation, CallFixupRef, ContextPaint, Function, IndirectEdge, Relocation, Symbol, SymbolKind,
};
pub use error::ProgramError;
pub use fast_map::{
    FastBuildHasher, FastEntry, FastHasher, FastMap, FastSet, LocalBitSet, LocalBitSetIter,
    new_fast_map, new_fast_map_with_capacity, new_fast_set, new_fast_set_with_capacity, serde_fast,
};
pub use fixup::{
    DecodeProblemKind, DecodeProblemReport, FixupId, FixupResolution, FixupStatus, LoaderFixupKind,
    LoaderFixupRequest, SpecFixupKind, SpecFixupRequest,
};
pub use id::{
    AddrRange, Address, AddressSpaceId, AddressSpaceKind, ArchId, BlockId, Confidence,
    DEFAULT_RAM_SPACE, Endianness, FuncId, Provenance, ProvenanceKind, RevisionId, SpaceInfo,
    SymbolId, TypeId, Varnode,
};
pub use isa_profile::{IsaFeatureProfile, NamedIsaFeature};
pub use memory::{MAX_PATCH_MATERIALIZE_BYTES, MemoryImage, Perms, Segment};
pub use modes::{
    AlignLog2, AlignedVpn, MmuMode, NB_MMU_MODES, ShadowTagMode, SourceCopyleftKind, SourceRole,
};
pub use pattern::{
    BytePattern, DEFAULT_MAX_MATCHES, MAX_PATTERN_LEN, MAX_PATTERN_SET_PATTERNS, MaskedByte,
    PatternError, PatternMatch, PatternSet, ScanOptions,
};
pub use policy::{AnalysisPolicy, DecompilePolicy};
pub use snapshot::ProgramSnapshot;
pub use soc::{
    GlobalTargetAddr, SocBusLink, SocLinkKind, SocRegionMapping, SocSharedRegion, SocTargetNode,
    SocTargetRole, SocTopology, TargetId,
};
pub use tx::ProgramTx;
pub use types::{
    FieldDef, MAX_ENUM_BITS, MAX_FLOAT_BITS, MAX_INT_BITS, MAX_POINTER_BYTES, ParamDef, TypeDef,
    TypeStore,
};
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
pub use wal::FileWal;
pub use wal::{
    MAX_WAL_FILE_BYTES, MAX_WAL_RECORD_BYTES, MemoryWal, WAL_HEADER_LEN, WAL_MAGIC, WAL_TAG_LEN,
    WAL_VERSION, WalOp, WalPrefix, WalRecord, WalSink, decode_wal_stream, decode_wal_stream_prefix,
    encode_wal_record,
};

/// Architecture layer assigned to this crate (`0..=5`).
pub const LAYER: u8 = 0;

/// Canonical crate identifier.
pub const CRATE_NAME: &str = "gndli-core";

/// Direct internal workspace dependencies of `gndli-core`.
pub const DIRECT_DEPS: &[&str] = &[];

/// Return the crate package version string.
#[must_use]
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

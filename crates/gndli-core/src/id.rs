//! Fundamental identifiers, address spaces, ranges, varnodes, revisions, and provenance.

use alloc::string::String;
use core::fmt;

use serde::{Deserialize, Serialize};

use crate::error::ProgramError;

/// Default RAM address space identifier populated by [`crate::ProgramDb::new`].
pub const DEFAULT_RAM_SPACE: AddressSpaceId = AddressSpaceId(0);

/// Advance an entity identifier counter, wrapping `u64::MAX` back to `1` (skipping `0`).
pub(crate) const fn next_nonzero_u64(value: u64) -> u64 {
    if value == u64::MAX { 1 } else { value + 1 }
}

/// Opaque index identifying an address space within a program or ISA.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct AddressSpaceId(pub u16);

impl AddressSpaceId {
    /// Return the underlying raw `u16` identifier.
    #[must_use]
    pub const fn raw(self) -> u16 {
        self.0
    }
}

impl fmt::Display for AddressSpaceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "space({})", self.0)
    }
}

/// Semantic classification of an address space.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum AddressSpaceKind {
    /// Byte- or word-addressed primary memory (RAM/ROM/MMIO).
    Ram,
    /// Architectural register file space.
    Register,
    /// Per-instruction (or per-packet) temporary scratch space.
    Unique,
    /// Immediate/constant pseudo-space (offset carries the literal value).
    Constant,
    /// Abstract stack-frame space.
    Stack,
    /// Overlay address space layered over another space.
    Overlay,
    /// Any other target-specific address space.
    Other,
}

impl fmt::Display for AddressSpaceKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Ram => "ram",
            Self::Register => "register",
            Self::Unique => "unique",
            Self::Constant => "const",
            Self::Stack => "stack",
            Self::Overlay => "overlay",
            Self::Other => "other",
        };
        f.write_str(label)
    }
}

/// Metadata describing a registered address space inside [`crate::ProgramDb`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SpaceInfo {
    /// Unique numeric identifier of the space.
    pub id: AddressSpaceId,
    /// Unique human-readable space name (e.g., `"ram"`, `"register"`, `"csreg"`).
    pub name: String,
    /// Semantic kind of the space.
    pub kind: AddressSpaceKind,
    /// Address width in bytes (`1..=8`).
    pub addr_bytes: u8,
    /// Bytes per addressable unit (`>= 1`; `1` for byte-addressed spaces).
    pub wordsize: u32,
    /// Whether multi-byte accesses in this space default to big-endian byte order.
    pub big_endian: bool,
    /// Whether this space is the default code/data space for the program.
    pub is_default: bool,
}

impl SpaceInfo {
    /// Construct and validate a new [`SpaceInfo`].
    pub fn new(
        id: AddressSpaceId,
        name: impl Into<String>,
        kind: AddressSpaceKind,
        addr_bytes: u8,
        wordsize: u32,
        big_endian: bool,
        is_default: bool,
    ) -> Result<Self, ProgramError> {
        let info = Self {
            id,
            name: name.into(),
            kind,
            addr_bytes,
            wordsize,
            big_endian,
            is_default,
        };
        info.validate()?;
        Ok(info)
    }

    /// Construct a byte-addressed default RAM space.
    pub fn ram(
        id: AddressSpaceId,
        name: impl Into<String>,
        addr_bytes: u8,
        endian: Endianness,
        is_default: bool,
    ) -> Result<Self, ProgramError> {
        Self::new(
            id,
            name,
            AddressSpaceKind::Ram,
            addr_bytes,
            1,
            endian == Endianness::Big,
            is_default,
        )
    }

    /// Validate all structural invariants of this space descriptor.
    pub fn validate(&self) -> Result<(), ProgramError> {
        if self.name.is_empty() {
            return Err(ProgramError::EmptySpaceName(self.id));
        }
        if self.addr_bytes == 0 || self.addr_bytes > 8 {
            return Err(ProgramError::InvalidSpaceAddrBytes {
                space: self.id,
                addr_bytes: self.addr_bytes,
            });
        }
        if self.wordsize == 0 {
            return Err(ProgramError::InvalidSpaceWordsize {
                space: self.id,
                wordsize: self.wordsize,
            });
        }
        Ok(())
    }

    /// Return this space's [`Endianness`].
    #[must_use]
    pub const fn endianness(&self) -> Endianness {
        if self.big_endian {
            Endianness::Big
        } else {
            Endianness::Little
        }
    }
}

/// Qualified address: `(space, byte_offset)`.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct Address {
    /// Address space containing this location.
    pub space: AddressSpaceId,
    /// Offset within `space`.
    pub offset: u64,
}

impl Address {
    /// Create a new [`Address`].
    #[must_use]
    pub const fn new(space: AddressSpaceId, offset: u64) -> Self {
        Self { space, offset }
    }

    /// Add `delta` to the offset, returning `None` on overflow.
    #[must_use]
    pub const fn checked_add(self, delta: u64) -> Option<Self> {
        match self.offset.checked_add(delta) {
            Some(offset) => Some(Self {
                space: self.space,
                offset,
            }),
            None => None,
        }
    }

    /// Subtract `delta` from the offset, returning `None` on underflow.
    #[must_use]
    pub const fn checked_sub(self, delta: u64) -> Option<Self> {
        match self.offset.checked_sub(delta) {
            Some(offset) => Some(Self {
                space: self.space,
                offset,
            }),
            None => None,
        }
    }

    /// Add `delta` to the offset, returning [`ProgramError::AddressOverflow`] on overflow.
    pub fn try_add(self, delta: u64) -> Result<Self, ProgramError> {
        self.checked_add(delta)
            .ok_or(ProgramError::AddressOverflow {
                space: self.space,
                offset: self.offset,
                len: delta,
            })
    }
}

impl fmt::Display for Address {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "s{}:{:#x}", self.space.0, self.offset)
    }
}

/// Half-open address range `[start, end)` within a single [`AddressSpaceId`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct AddrRange {
    /// Address space of the range.
    pub space: AddressSpaceId,
    /// Inclusive start offset.
    pub start: u64,
    /// Exclusive end offset. Invariant: `start <= end`.
    pub end: u64,
}

impl AddrRange {
    /// Construct a validated half-open range `[start, end)`, enforcing `start <= end`.
    pub fn new(space: AddressSpaceId, start: u64, end: u64) -> Result<Self, ProgramError> {
        if start > end {
            return Err(ProgramError::InvalidRange { space, start, end });
        }
        Ok(Self { space, start, end })
    }

    /// Construct a validated range `[start, start + len)`, checking for `u64` overflow.
    pub fn from_len(space: AddressSpaceId, start: u64, len: u64) -> Result<Self, ProgramError> {
        let end = start
            .checked_add(len)
            .ok_or(ProgramError::AddressOverflow {
                space,
                offset: start,
                len,
            })?;
        Ok(Self { space, start, end })
    }

    /// Verify the `start <= end` invariant.
    pub fn validate(self) -> Result<(), ProgramError> {
        if self.start > self.end {
            return Err(ProgramError::InvalidRange {
                space: self.space,
                start: self.start,
                end: self.end,
            });
        }
        Ok(())
    }

    /// Return the inclusive start [`Address`].
    #[must_use]
    pub const fn start_addr(self) -> Address {
        Address::new(self.space, self.start)
    }

    /// Return the exclusive end [`Address`].
    #[must_use]
    pub const fn end_addr(self) -> Address {
        Address::new(self.space, self.end)
    }

    /// Return the length `end - start` in addressable units (0 if `start >= end`).
    #[must_use]
    pub const fn len(self) -> u64 {
        self.end.saturating_sub(self.start)
    }

    /// Return `true` when the range contains zero addresses (`start >= end`).
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.start >= self.end
    }

    /// Return `true` if `addr` lies inside `[start, end)` in the same space.
    #[must_use]
    pub const fn contains(self, addr: Address) -> bool {
        addr.space.0 == self.space.0 && addr.offset >= self.start && addr.offset < self.end
    }

    /// Return `true` if every address in `other` is contained within `self`.
    #[must_use]
    pub const fn contains_range(self, other: Self) -> bool {
        self.space.0 == other.space.0
            && other.start <= other.end
            && self.start <= other.start
            && other.end <= self.end
    }

    /// Return `true` if `self` and `other` share at least one address in the same space.
    #[must_use]
    pub const fn overlaps(self, other: Self) -> bool {
        self.space.0 == other.space.0
            && !self.is_empty()
            && !other.is_empty()
            && self.start < other.end
            && other.start < self.end
    }

    /// Return the non-empty intersection of `self` and `other`, if any.
    #[must_use]
    pub const fn intersect(self, other: Self) -> Option<Self> {
        if !self.overlaps(other) {
            return None;
        }
        let start = if self.start > other.start {
            self.start
        } else {
            other.start
        };
        let end = if self.end < other.end {
            self.end
        } else {
            other.end
        };
        Some(Self {
            space: self.space,
            start,
            end,
        })
    }
}

impl fmt::Display for AddrRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "s{}:[{:#x}, {:#x})", self.space.0, self.start, self.end)
    }
}

/// Byte ordering for multi-byte values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Endianness {
    /// Least-significant byte first.
    Little,
    /// Most-significant byte first.
    Big,
}

impl Endianness {
    /// Decode a `u16` using this byte order.
    #[must_use]
    pub const fn read_u16(self, bytes: [u8; 2]) -> u16 {
        match self {
            Self::Little => u16::from_le_bytes(bytes),
            Self::Big => u16::from_be_bytes(bytes),
        }
    }

    /// Decode a `u32` using this byte order.
    #[must_use]
    pub const fn read_u32(self, bytes: [u8; 4]) -> u32 {
        match self {
            Self::Little => u32::from_le_bytes(bytes),
            Self::Big => u32::from_be_bytes(bytes),
        }
    }

    /// Decode a `u64` using this byte order.
    #[must_use]
    pub const fn read_u64(self, bytes: [u8; 8]) -> u64 {
        match self {
            Self::Little => u64::from_le_bytes(bytes),
            Self::Big => u64::from_be_bytes(bytes),
        }
    }

    /// Encode a `u16` using this byte order.
    #[must_use]
    pub const fn write_u16(self, value: u16) -> [u8; 2] {
        match self {
            Self::Little => value.to_le_bytes(),
            Self::Big => value.to_be_bytes(),
        }
    }

    /// Encode a `u32` using this byte order.
    #[must_use]
    pub const fn write_u32(self, value: u32) -> [u8; 4] {
        match self {
            Self::Little => value.to_le_bytes(),
            Self::Big => value.to_be_bytes(),
        }
    }

    /// Encode a `u64` using this byte order.
    #[must_use]
    pub const fn write_u64(self, value: u64) -> [u8; 8] {
        match self {
            Self::Little => value.to_le_bytes(),
            Self::Big => value.to_be_bytes(),
        }
    }
}

impl fmt::Display for Endianness {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Little => f.write_str("little"),
            Self::Big => f.write_str("big"),
        }
    }
}

/// Target instruction-set architecture identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ArchId {
    /// 32-bit x86 (IA-32).
    X86,
    /// 64-bit x86-64 (AMD64).
    X86_64,
    /// 32-bit ARM (A32 / AArch32).
    Arm,
    /// 16/32-bit ARM Thumb / Thumb-2 (T32).
    Thumb,
    /// 64-bit ARM (AArch64 / A64).
    Aarch64,
    /// 32-bit RISC-V (RV32).
    Riscv32,
    /// 64-bit RISC-V (RV64).
    Riscv64,
    /// 32-bit MIPS.
    Mips32,
    /// 64-bit MIPS.
    Mips64,
    /// User-defined or extension architecture identifier.
    Custom(u32),
}

impl ArchId {
    /// Return the conventional pointer width in bytes for known architectures.
    #[must_use]
    pub const fn default_pointer_bytes(self) -> Option<u8> {
        match self {
            Self::X86 | Self::Arm | Self::Thumb | Self::Riscv32 | Self::Mips32 => Some(4),
            Self::X86_64 | Self::Aarch64 | Self::Riscv64 | Self::Mips64 => Some(8),
            Self::Custom(_) => None,
        }
    }

    /// Return the conventional default endianness for known architectures.
    #[must_use]
    pub const fn default_endianness(self) -> Option<Endianness> {
        match self {
            Self::X86
            | Self::X86_64
            | Self::Arm
            | Self::Thumb
            | Self::Aarch64
            | Self::Riscv32
            | Self::Riscv64 => Some(Endianness::Little),
            Self::Mips32 | Self::Mips64 | Self::Custom(_) => None,
        }
    }
}

impl fmt::Display for ArchId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::X86 => f.write_str("x86"),
            Self::X86_64 => f.write_str("x86_64"),
            Self::Arm => f.write_str("arm"),
            Self::Thumb => f.write_str("thumb"),
            Self::Aarch64 => f.write_str("aarch64"),
            Self::Riscv32 => f.write_str("riscv32"),
            Self::Riscv64 => f.write_str("riscv64"),
            Self::Mips32 => f.write_str("mips32"),
            Self::Mips64 => f.write_str("mips64"),
            Self::Custom(id) => write!(f, "custom({id})"),
        }
    }
}

/// A contiguous typed-size storage location in any address space.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Varnode {
    /// Address space containing this storage location.
    pub space: AddressSpaceId,
    /// Offset within `space` (or literal value when `space` is `Constant`).
    pub offset: u64,
    /// Width in bytes. Invariant: `size > 0`.
    pub size: u32,
}

impl Varnode {
    /// Construct a validated [`Varnode`], enforcing `size > 0`.
    ///
    /// Note that `offset + size` is intentionally allowed to exceed `u64::MAX` so
    /// [`AddressSpaceKind::Constant`] varnodes can hold arbitrary 64-bit bit patterns
    /// such as `u64::MAX`. Use [`Self::end_offset`] or [`Self::to_range`] when
    /// interpreting a varnode as a memory or register byte span.
    pub fn new(space: AddressSpaceId, offset: u64, size: u32) -> Result<Self, ProgramError> {
        if size == 0 {
            return Err(ProgramError::InvalidVarnodeSize {
                space,
                offset,
                size,
            });
        }
        Ok(Self {
            space,
            offset,
            size,
        })
    }

    /// Verify the `size > 0` invariant.
    pub fn validate(self) -> Result<(), ProgramError> {
        if self.size == 0 {
            return Err(ProgramError::InvalidVarnodeSize {
                space: self.space,
                offset: self.offset,
                size: self.size,
            });
        }
        Ok(())
    }

    /// Return the base [`Address`] of this varnode.
    #[must_use]
    pub const fn addr(self) -> Address {
        Address::new(self.space, self.offset)
    }

    /// Return `offset + size`, or `None` if it overflows `u64`.
    #[must_use]
    pub const fn end_offset(self) -> Option<u64> {
        self.offset.checked_add(self.size as u64)
    }

    /// Convert this varnode into a half-open [`AddrRange`].
    pub fn to_range(self) -> Result<AddrRange, ProgramError> {
        self.validate()?;
        AddrRange::from_len(self.space, self.offset, u64::from(self.size))
    }

    /// Return `true` if `self` and `other` occupy overlapping bytes in the same space.
    #[must_use]
    pub const fn overlaps(self, other: Self) -> bool {
        if self.space.0 != other.space.0 || self.size == 0 || other.size == 0 {
            return false;
        }
        let a_start = self.offset as u128;
        let a_end = a_start + self.size as u128;
        let b_start = other.offset as u128;
        let b_end = b_start + other.size as u128;
        a_start < b_end && b_start < a_end
    }
}

impl fmt::Display for Varnode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "s{}:{:#x}:{}", self.space.0, self.offset, self.size)
    }
}

/// Unique identifier for a symbol inside [`crate::ProgramDb`].
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct SymbolId(pub u64);

impl fmt::Display for SymbolId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "sym#{}", self.0)
    }
}

/// Unique identifier for a type inside [`crate::TypeStore`].
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct TypeId(pub u64);

impl fmt::Display for TypeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "type#{}", self.0)
    }
}

/// Unique identifier for a function inside [`crate::ProgramDb`].
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct FuncId(pub u64);

impl fmt::Display for FuncId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "func#{}", self.0)
    }
}

/// Unique identifier for a basic block.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct BlockId(pub u64);

impl fmt::Display for BlockId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "bb#{}", self.0)
    }
}

/// Monotonic WAL revision plus 256-bit canonical BLAKE3 state digest.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct RevisionId {
    /// Monotonically increasing revision sequence number (`0` for the initial state).
    pub seq: u64,
    /// Canonical BLAKE3 digest of the entire `ProgramSnapshot` at this revision.
    pub digest: [u8; 32],
}

impl RevisionId {
    /// Format the full 32-byte digest as lowercase hexadecimal.
    #[must_use]
    pub fn digest_hex(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(64);
        for byte in self.digest {
            out.push(HEX[(byte >> 4) as usize] as char);
            out.push(HEX[(byte & 0x0f) as usize] as char);
        }
        out
    }
}

impl fmt::Display for RevisionId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "r{}:", self.seq)?;
        for byte in &self.digest[..8] {
            write!(f, "{byte:02x}")?;
        }
        Ok(())
    }
}

/// Origin category of a program fact recorded in [`crate::ProgramDb`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ProvenanceKind {
    /// Emitted directly by a binary format loader (ELF, PE, Mach-O, DWARF, raw).
    Loader,
    /// Emitted by instruction decoding or disassembly.
    Disassembler,
    /// Derived by static analysis (CFG recovery, dataflow, type inference).
    StaticAnalysis,
    /// Observed during dynamic execution or emulation.
    DynamicTrace,
    /// Matched via function signature or binary diffing.
    SignatureMatch,
    /// Entered or confirmed explicitly by a human user.
    User,
    /// Proposed or confirmed by an automated agent.
    Agent,
}

impl fmt::Display for ProvenanceKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Loader => "loader",
            Self::Disassembler => "disassembler",
            Self::StaticAnalysis => "static",
            Self::DynamicTrace => "dynamic",
            Self::SignatureMatch => "signature",
            Self::User => "user",
            Self::Agent => "agent",
        };
        f.write_str(label)
    }
}

/// Normalized confidence score in basis points (`0..=10_000`).
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub struct Confidence(pub u16);

impl Confidence {
    /// Maximum valid basis-point score (`100.00%`).
    pub const MAX_BPS: u16 = 10_000;
    /// Zero confidence (`0.00%`).
    pub const MIN: Self = Self(0);
    /// Full confidence (`100.00%`).
    pub const MAX: Self = Self(Self::MAX_BPS);

    /// Construct a validated [`Confidence`], rejecting values above [`Self::MAX_BPS`].
    pub fn new(bps: u16) -> Result<Self, ProgramError> {
        if bps > Self::MAX_BPS {
            return Err(ProgramError::InvalidConfidence(bps));
        }
        Ok(Self(bps))
    }

    /// Construct a [`Confidence`] clamped to `0..=10_000`.
    #[must_use]
    pub const fn new_clamped(bps: u16) -> Self {
        if bps > Self::MAX_BPS {
            Self(Self::MAX_BPS)
        } else {
            Self(bps)
        }
    }

    /// Return the raw basis-point value.
    #[must_use]
    pub const fn bps(self) -> u16 {
        self.0
    }

    /// Verify that the inner value is within `0..=10_000`.
    pub fn validate(self) -> Result<(), ProgramError> {
        if self.0 > Self::MAX_BPS {
            return Err(ProgramError::InvalidConfidence(self.0));
        }
        Ok(())
    }
}

impl fmt::Display for Confidence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{:02}%", self.0 / 100, self.0 % 100)
    }
}

/// Attribution metadata attached to persisted facts in [`crate::ProgramDb`].
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Provenance {
    /// Source category of the fact.
    pub kind: ProvenanceKind,
    /// Confidence score in basis points (`0..=10_000`).
    pub confidence: Confidence,
    /// Revision number when the fact was recorded (informational metadata).
    pub revision: u64,
    /// Short human-readable note identifying the producer or rule.
    pub source_note: String,
}

impl Provenance {
    /// Construct a validated [`Provenance`].
    pub fn new(
        kind: ProvenanceKind,
        confidence: Confidence,
        revision: u64,
        source_note: impl Into<String>,
    ) -> Result<Self, ProgramError> {
        confidence.validate()?;
        Ok(Self {
            kind,
            confidence,
            revision,
            source_note: source_note.into(),
        })
    }

    /// Construct a full-confidence (`10_000` bps) provenance entry at revision `0`.
    #[must_use]
    pub fn certain(kind: ProvenanceKind, source_note: impl Into<String>) -> Self {
        Self {
            kind,
            confidence: Confidence::MAX,
            revision: 0,
            source_note: source_note.into(),
        }
    }
}

impl fmt::Display for Provenance {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.source_note.is_empty() {
            write!(f, "{} ({}, r{})", self.kind, self.confidence, self.revision)
        } else {
            write!(
                f,
                "{} ({}, r{}, {})",
                self.kind, self.confidence, self.revision, self.source_note
            )
        }
    }
}

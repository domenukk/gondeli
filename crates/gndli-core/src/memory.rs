//! Deterministic segmented memory image with explicit permissions and zero-fill semantics.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;

use bitflags::bitflags;
use serde::{Deserialize, Serialize};

use crate::error::ProgramError;
use crate::id::{AddrRange, Address, AddressSpaceId, Endianness, Provenance};

/// Maximum initial buffer capacity pre-allocated for a single [`MemoryImage::read_bytes`] call.
const INITIAL_READ_CAP: usize = 64 * 1024;

/// Maximum newly materialized zero-fill bytes allowed per segment in a single
/// [`MemoryImage::patch_bytes`] call (256 MiB), preventing OOM on huge sparse `.bss` patches.
pub const MAX_PATCH_MATERIALIZE_BYTES: usize = 256 * 1024 * 1024;

mod arc_bytes {
    use alloc::sync::Arc;
    use alloc::vec::Vec;
    use core::fmt;

    use serde::de::{SeqAccess, Visitor};
    use serde::{Deserializer, Serializer};

    pub fn serialize<S: Serializer>(bytes: &Arc<[u8]>, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(bytes.as_ref())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Arc<[u8]>, D::Error> {
        struct ArcBytesVisitor;

        impl<'de> Visitor<'de> for ArcBytesVisitor {
            type Value = Arc<[u8]>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a byte slice or sequence of bytes")
            }

            fn visit_bytes<E: serde::de::Error>(self, v: &[u8]) -> Result<Self::Value, E> {
                Ok(Arc::from(v))
            }

            fn visit_byte_buf<E: serde::de::Error>(self, v: Vec<u8>) -> Result<Self::Value, E> {
                Ok(Arc::from(v))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let cap = seq.size_hint().unwrap_or(0).min(super::INITIAL_READ_CAP);
                let mut buf = Vec::with_capacity(cap);
                while let Some(byte) = seq.next_element::<u8>()? {
                    buf.push(byte);
                }
                Ok(Arc::from(buf))
            }
        }

        deserializer.deserialize_byte_buf(ArcBytesVisitor)
    }
}

bitflags! {
    /// Memory protection flags for a [`Segment`].
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
    pub struct Perms: u8 {
        /// Segment may be read.
        const READ = 0b001;
        /// Segment may be written.
        const WRITE = 0b010;
        /// Segment may be executed.
        const EXECUTE = 0b100;
        /// Convenience combination `READ | WRITE`.
        const RW = Self::READ.bits() | Self::WRITE.bits();
        /// Convenience combination `READ | EXECUTE`.
        const RX = Self::READ.bits() | Self::EXECUTE.bits();
        /// Convenience combination `READ | WRITE | EXECUTE`.
        const RWX = Self::READ.bits() | Self::WRITE.bits() | Self::EXECUTE.bits();
    }
}

impl fmt::Display for Perms {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let r = if self.contains(Self::READ) { 'r' } else { '-' };
        let w = if self.contains(Self::WRITE) { 'w' } else { '-' };
        let x = if self.contains(Self::EXECUTE) {
            'x'
        } else {
            '-'
        };
        write!(f, "{r}{w}{x}")
    }
}

/// A contiguous non-empty memory segment within a single address space.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Segment {
    /// Half-open virtual range covered by this segment.
    pub range: AddrRange,
    /// Access permissions.
    pub perms: Perms,
    /// Human-readable segment or section name.
    pub name: String,
    /// Optional backing file offset where `bytes` originated.
    pub file_offset: Option<u64>,
    /// Number of leading initialized bytes stored in `bytes`.
    pub initialized_len: u64,
    /// Whether reads past `initialized_len` (within `range`) return zeros.
    pub zero_fill: bool,
    /// Immutable copy-on-write byte backing of length `initialized_len`.
    #[serde(with = "arc_bytes")]
    pub bytes: Arc<[u8]>,
    /// Attribution metadata for this segment.
    pub provenance: Provenance,
}

impl Segment {
    /// Construct a validated [`Segment`] whose `initialized_len` equals `bytes.len()`.
    pub fn new(
        range: AddrRange,
        perms: Perms,
        name: impl Into<String>,
        file_offset: Option<u64>,
        zero_fill: bool,
        bytes: impl Into<Arc<[u8]>>,
        provenance: Provenance,
    ) -> Result<Self, ProgramError> {
        let bytes = bytes.into();
        let initialized_len = bytes.len() as u64;
        let seg = Self {
            range,
            perms,
            name: name.into(),
            file_offset,
            initialized_len,
            zero_fill,
            bytes,
            provenance,
        };
        seg.validate()?;
        Ok(seg)
    }

    /// Construct a fully initialized segment where `bytes.len() == range.len()`.
    pub fn initialized(
        range: AddrRange,
        perms: Perms,
        name: impl Into<String>,
        file_offset: Option<u64>,
        bytes: impl Into<Arc<[u8]>>,
        provenance: Provenance,
    ) -> Result<Self, ProgramError> {
        let bytes = bytes.into();
        let name = name.into();
        range.validate()?;
        if bytes.len() as u64 != range.len() {
            return Err(ProgramError::InvalidSegment {
                name,
                reason: format!(
                    "initialized segment byte length {} does not match range length {}",
                    bytes.len(),
                    range.len()
                ),
            });
        }
        Self::new(range, perms, name, file_offset, false, bytes, provenance)
    }

    /// Construct a zero-filled uninitialized (`.bss`) segment with no backing allocation.
    pub fn zero_filled(
        range: AddrRange,
        perms: Perms,
        name: impl Into<String>,
        provenance: Provenance,
    ) -> Result<Self, ProgramError> {
        Self::new(range, perms, name, None, true, Vec::new(), provenance)
    }

    /// Construct a non-zero-filled uninitialized segment whose reads fail with `Unmapped`.
    pub fn uninitialized(
        range: AddrRange,
        perms: Perms,
        name: impl Into<String>,
        provenance: Provenance,
    ) -> Result<Self, ProgramError> {
        Self::new(range, perms, name, None, false, Vec::new(), provenance)
    }

    /// Validate all structural invariants of this segment.
    pub fn validate(&self) -> Result<(), ProgramError> {
        self.range.validate()?;
        if self.range.is_empty() {
            return Err(ProgramError::InvalidSegment {
                name: self.name.clone(),
                reason: "segment range must be non-empty".to_string(),
            });
        }
        let byte_len = self.bytes.len() as u64;
        if self.initialized_len != byte_len {
            return Err(ProgramError::InvalidSegment {
                name: self.name.clone(),
                reason: format!(
                    "initialized_len ({}) does not match bytes.len() ({byte_len})",
                    self.initialized_len
                ),
            });
        }
        if self.initialized_len > self.range.len() {
            return Err(ProgramError::InvalidSegment {
                name: self.name.clone(),
                reason: format!(
                    "initialized_len ({}) exceeds range length ({})",
                    self.initialized_len,
                    self.range.len()
                ),
            });
        }
        self.provenance.confidence.validate()?;
        Ok(())
    }
}

/// Deterministic collection of non-overlapping [`Segment`]s keyed by `(space, start)`.
///
/// Serializes as a canonically sorted sequence of [`Segment`]s so both binary
/// (`postcard`) and text (`serde_json`) formats roundtrip without tuple map keys.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(try_from = "Vec<Segment>")]
pub struct MemoryImage {
    segments: BTreeMap<(AddressSpaceId, u64), Segment>,
}

impl Serialize for MemoryImage {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.segments.values())
    }
}

impl TryFrom<Vec<Segment>> for MemoryImage {
    type Error = ProgramError;

    fn try_from(segments: Vec<Segment>) -> Result<Self, Self::Error> {
        let mut image = Self::new();
        for seg in segments {
            image.add_segment(seg)?;
        }
        Ok(image)
    }
}

impl MemoryImage {
    /// Create an empty [`MemoryImage`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            segments: BTreeMap::new(),
        }
    }

    /// Insert a validated non-overlapping segment.
    pub fn add_segment(&mut self, seg: Segment) -> Result<(), ProgramError> {
        seg.validate()?;
        let key = (seg.range.space, seg.range.start);
        if let Some((_, prev)) = self.segments.range(..=key).next_back()
            && prev.range.overlaps(seg.range)
        {
            return Err(ProgramError::OverlappingSegment {
                name: seg.name,
                range: seg.range,
                existing_name: prev.name.clone(),
                existing_range: prev.range,
            });
        }
        if let Some((_, next)) = self.segments.range(key..).next()
            && next.range.overlaps(seg.range)
        {
            return Err(ProgramError::OverlappingSegment {
                name: seg.name,
                range: seg.range,
                existing_name: next.name.clone(),
                existing_range: next.range,
            });
        }
        self.segments.insert(key, seg);
        Ok(())
    }

    /// Remove and return the segment starting at `start`, if present.
    pub fn remove_segment(&mut self, start: Address) -> Option<Segment> {
        self.segments.remove(&(start.space, start.offset))
    }

    /// Return the segment containing `addr`, if any.
    #[must_use]
    pub fn segment_at(&self, addr: Address) -> Option<&Segment> {
        let (_, seg) = self
            .segments
            .range(..=(addr.space, addr.offset))
            .next_back()?;
        seg.range.contains(addr).then_some(seg)
    }

    /// Iterate over all segments in deterministic `(space, start)` order.
    pub fn segments(&self) -> impl Iterator<Item = &Segment> {
        self.segments.values()
    }

    /// Iterate over all segments within `space` in ascending `start` order.
    pub fn segments_in_space(&self, space: AddressSpaceId) -> impl Iterator<Item = &Segment> {
        self.segments
            .range((space, 0)..=(space, u64::MAX))
            .map(|(_, seg)| seg)
    }

    /// Return the number of mapped segments.
    #[must_use]
    pub fn len(&self) -> usize {
        self.segments.len()
    }

    /// Return `true` when no segments are mapped.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.segments.is_empty()
    }

    /// Return the permissions of the segment containing `addr`, if mapped.
    #[must_use]
    pub fn permissions_at(&self, addr: Address) -> Option<Perms> {
        self.segment_at(addr).map(|seg| seg.perms)
    }

    /// Validate all segments and verify pairwise non-overlap and key alignment.
    pub fn validate(&self) -> Result<(), ProgramError> {
        let mut prev_seg: Option<&Segment> = None;
        for (&(space, start), seg) in &self.segments {
            seg.validate()?;
            if seg.range.space != space || seg.range.start != start {
                return Err(ProgramError::InvalidSegment {
                    name: seg.name.clone(),
                    reason: format!(
                        "segment map key ({space}, {start:#x}) does not match range {}",
                        seg.range
                    ),
                });
            }
            if let Some(prev) = prev_seg
                && prev.range.overlaps(seg.range)
            {
                return Err(ProgramError::OverlappingSegment {
                    name: seg.name.clone(),
                    range: seg.range,
                    existing_name: prev.name.clone(),
                    existing_range: prev.range,
                });
            }
            prev_seg = Some(seg);
        }
        Ok(())
    }

    /// Read exactly `buf.len()` bytes starting at `addr`, spanning contiguous segments.
    ///
    /// Explicit `zero_fill` tails return `0` bytes; unmapped addresses and
    /// non-zero-filled uninitialized regions return [`ProgramError::Unmapped`].
    pub fn read_into(&self, addr: Address, buf: &mut [u8]) -> Result<(), ProgramError> {
        let mut cursor = addr.offset;
        let mut written = 0usize;
        while written < buf.len() {
            let cur_addr = Address::new(addr.space, cursor);
            let seg = self
                .segment_at(cur_addr)
                .ok_or(ProgramError::Unmapped(cur_addr))?;
            let rel = cursor - seg.range.start;
            let remaining = buf.len() - written;
            let take = if rel < seg.initialized_len {
                let avail = (seg.initialized_len - rel) as usize;
                let n = remaining.min(avail);
                let start_idx = rel as usize;
                buf[written..written + n].copy_from_slice(&seg.bytes[start_idx..start_idx + n]);
                n
            } else if seg.zero_fill {
                let avail = (seg.range.end - cursor).min(remaining as u64) as usize;
                buf[written..written + avail].fill(0);
                avail
            } else {
                return Err(ProgramError::Unmapped(cur_addr));
            };
            written += take;
            if written < buf.len() {
                cursor = cursor
                    .checked_add(take as u64)
                    .ok_or(ProgramError::AddressOverflow {
                        space: addr.space,
                        offset: cursor,
                        len: take as u64,
                    })?;
            }
        }
        Ok(())
    }

    /// Read exactly `len` bytes starting at `addr` into a newly allocated `Vec<u8>`.
    ///
    /// Allocation grows incrementally per verified segment chunk so an oversized
    /// request against unmapped memory fails with [`ProgramError::Unmapped`]
    /// instead of pre-allocating `len` bytes up front.
    pub fn read_bytes(&self, addr: Address, len: usize) -> Result<Vec<u8>, ProgramError> {
        if len == 0 {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(len.min(INITIAL_READ_CAP));
        let mut cursor = addr.offset;
        while out.len() < len {
            let cur_addr = Address::new(addr.space, cursor);
            let seg = self
                .segment_at(cur_addr)
                .ok_or(ProgramError::Unmapped(cur_addr))?;
            let rel = cursor - seg.range.start;
            let remaining = len - out.len();
            let take = if rel < seg.initialized_len {
                let avail = (seg.initialized_len - rel) as usize;
                let n = remaining.min(avail);
                let start_idx = rel as usize;
                out.extend_from_slice(&seg.bytes[start_idx..start_idx + n]);
                n
            } else if seg.zero_fill {
                let avail = (seg.range.end - cursor).min(remaining as u64) as usize;
                out.resize(out.len() + avail, 0);
                avail
            } else {
                return Err(ProgramError::Unmapped(cur_addr));
            };
            if out.len() < len {
                cursor = cursor
                    .checked_add(take as u64)
                    .ok_or(ProgramError::AddressOverflow {
                        space: addr.space,
                        offset: cursor,
                        len: take as u64,
                    })?;
            }
        }
        Ok(out)
    }

    /// Read up to `max_len` readable contiguous bytes starting at `addr`, stopping at
    /// the first unmapped or non-zero-filled uninitialized byte.
    #[must_use]
    pub fn read_available(&self, addr: Address, max_len: usize) -> Vec<u8> {
        if max_len == 0 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(max_len.min(INITIAL_READ_CAP));
        let mut cursor = addr.offset;
        while out.len() < max_len {
            let cur_addr = Address::new(addr.space, cursor);
            let Some(seg) = self.segment_at(cur_addr) else {
                break;
            };
            let rel = cursor - seg.range.start;
            let remaining = max_len - out.len();
            let take = if rel < seg.initialized_len {
                let avail = (seg.initialized_len - rel) as usize;
                let n = remaining.min(avail);
                let start_idx = rel as usize;
                out.extend_from_slice(&seg.bytes[start_idx..start_idx + n]);
                n
            } else if seg.zero_fill {
                let avail = (seg.range.end - cursor).min(remaining as u64) as usize;
                out.resize(out.len() + avail, 0);
                avail
            } else {
                break;
            };
            if out.len() < max_len {
                match cursor.checked_add(take as u64) {
                    Some(next) => cursor = next,
                    None => break,
                }
            }
        }
        out
    }

    /// Read a single byte at `addr`.
    pub fn read_u8(&self, addr: Address) -> Result<u8, ProgramError> {
        let mut buf = [0u8; 1];
        self.read_into(addr, &mut buf)?;
        Ok(buf[0])
    }

    /// Read a 16-bit unsigned integer at `addr` using `endian`.
    pub fn read_u16(&self, addr: Address, endian: Endianness) -> Result<u16, ProgramError> {
        let mut buf = [0u8; 2];
        self.read_into(addr, &mut buf)?;
        Ok(endian.read_u16(buf))
    }

    /// Read a 32-bit unsigned integer at `addr` using `endian`.
    pub fn read_u32(&self, addr: Address, endian: Endianness) -> Result<u32, ProgramError> {
        let mut buf = [0u8; 4];
        self.read_into(addr, &mut buf)?;
        Ok(endian.read_u32(buf))
    }

    /// Read a 64-bit unsigned integer at `addr` using `endian`.
    pub fn read_u64(&self, addr: Address, endian: Endianness) -> Result<u64, ProgramError> {
        let mut buf = [0u8; 8];
        self.read_into(addr, &mut buf)?;
        Ok(endian.read_u64(buf))
    }

    /// Atomically write `data` starting at `addr` across one or more contiguous mapped segments.
    ///
    /// Permits patching read-only/executable segments for relocations and self-modifying code.
    /// If any byte falls in unmapped space (or leaves a non-zero-filled gap past
    /// `initialized_len`), no segment is modified.
    pub fn write_bytes(&mut self, addr: Address, data: &[u8]) -> Result<(), ProgramError> {
        self.patch_bytes(addr, data)
    }

    /// Atomically patch `data` starting at `addr` across one or more contiguous mapped segments.
    ///
    /// Writes into a `zero_fill` tail materialize leading zeros up to the written offset and
    /// advance `initialized_len`; once `initialized_len == seg.range.len()` no sparse zero-fill
    /// tail remains and `seg.zero_fill` is cleared to `false`. Original `seg.file_offset` is
    /// preserved so code-cave and binary-export diffing can still resolve segment file offsets.
    /// Writes past `initialized_len` in a non-zero-filled segment return [`ProgramError::Unmapped`]
    /// if they would leave an uninitialized gap.
    pub fn patch_bytes(&mut self, addr: Address, data: &[u8]) -> Result<(), ProgramError> {
        if data.is_empty() {
            return Ok(());
        }
        // First pass: validate coverage without mutating any segment.
        let mut plan: Vec<((AddressSpaceId, u64), usize, usize)> = Vec::new();
        let mut cursor = addr.offset;
        let mut offset_in_data = 0usize;
        while offset_in_data < data.len() {
            let cur_addr = Address::new(addr.space, cursor);
            let seg = self
                .segment_at(cur_addr)
                .ok_or(ProgramError::Unmapped(cur_addr))?;
            let rel = cursor - seg.range.start;
            if !seg.zero_fill && rel > seg.initialized_len {
                return Err(ProgramError::Unmapped(Address::new(
                    addr.space,
                    seg.range.start + seg.initialized_len,
                )));
            }
            let remaining = data.len() - offset_in_data;
            let avail = (seg.range.end - cursor).min(remaining as u64) as usize;
            let rel_usize = usize::try_from(rel).map_err(|_err| ProgramError::AddressOverflow {
                space: addr.space,
                offset: cursor,
                len: avail as u64,
            })?;
            let Some(end_idx) = rel_usize.checked_add(avail) else {
                return Err(ProgramError::AddressOverflow {
                    space: addr.space,
                    offset: cursor,
                    len: avail as u64,
                });
            };
            if end_idx > seg.bytes.len() && end_idx - seg.bytes.len() > MAX_PATCH_MATERIALIZE_BYTES
            {
                return Err(ProgramError::InvalidSegment {
                    name: seg.name.clone(),
                    reason: format!(
                        "patch materializes {} bytes past initialized_len (limit {MAX_PATCH_MATERIALIZE_BYTES})",
                        end_idx - seg.bytes.len()
                    ),
                });
            }
            plan.push(((seg.range.space, seg.range.start), rel_usize, avail));
            offset_in_data += avail;
            if offset_in_data < data.len() {
                cursor = cursor
                    .checked_add(avail as u64)
                    .ok_or(ProgramError::AddressOverflow {
                        space: addr.space,
                        offset: cursor,
                        len: avail as u64,
                    })?;
            }
        }

        // Second pass: apply copy-on-write updates.
        let mut src_off = 0usize;
        for (key, rel_usize, len) in plan {
            let Some(seg) = self.segments.get_mut(&key) else {
                return Err(ProgramError::Unmapped(Address::new(key.0, key.1)));
            };
            let end_idx = rel_usize + len;
            let mut buf = seg.bytes.to_vec();
            if end_idx > buf.len() {
                buf.resize(end_idx, 0);
            }
            buf[rel_usize..end_idx].copy_from_slice(&data[src_off..src_off + len]);
            seg.initialized_len = buf.len() as u64;
            if seg.initialized_len == seg.range.len() {
                seg.zero_fill = false;
            }
            seg.bytes = Arc::from(buf);
            src_off += len;
        }
        Ok(())
    }
}

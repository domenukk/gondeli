//! Framed, BLAKE3-checksummed write-ahead log (WAL) for transactional `ProgramDb` commits.
//!
//! Each WAL frame uses fixed little-endian framing:
//! - `[0..4]`: magic bytes [`WAL_MAGIC`] (`b"GWAL"`)
//! - `[4..6]`: format version [`WAL_VERSION`] (`u16`, little-endian)
//! - `[6..10]`: payload byte length (`u32`, little-endian)
//! - `[10..10 + payload_len]`: canonical `postcard`-encoded [`WalRecord`]
//! - `[10 + payload_len..42 + payload_len]`: 32-byte BLAKE3 tag over `header || payload`

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
use std::fs::{File, OpenOptions};
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
use std::io::{self, Read, Write};
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::entities::{
    Annotation, CallFixupRef, ContextPaint, Function, IndirectEdge, Relocation, Symbol,
};
use crate::error::ProgramError;
use crate::id::{
    AddrRange, Address, AddressSpaceId, ArchId, Endianness, FuncId, SpaceInfo, SymbolId, TypeId,
};
use crate::memory::Segment;
use crate::types::TypeDef;

/// 4-byte magic prefix identifying a Gondeli WAL frame.
pub const WAL_MAGIC: [u8; 4] = *b"GWAL";

/// Current WAL frame format version.
pub const WAL_VERSION: u16 = 1;

/// Fixed frame header length in bytes (`magic + version + payload_len`).
pub const WAL_HEADER_LEN: usize = 10;

/// Trailing BLAKE3 digest tag length in bytes.
pub const WAL_TAG_LEN: usize = 32;

/// Maximum permitted serialized payload length for a single WAL record (256 MiB).
pub const MAX_WAL_RECORD_BYTES: u32 = 256 * 1024 * 1024;

/// Default maximum total file length accepted when reading a [`FileWal`] (512 MiB).
pub const MAX_WAL_FILE_BYTES: u64 = 512 * 1024 * 1024;

mod vec_bytes {
    use alloc::vec::Vec;
    use core::fmt;

    use serde::de::{SeqAccess, Visitor};
    use serde::{Deserializer, Serializer};

    const INITIAL_CAP: usize = 64 * 1024;

    pub fn serialize<S: Serializer>(bytes: &[u8], serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(bytes)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<u8>, D::Error> {
        struct VecBytesVisitor;

        impl<'de> Visitor<'de> for VecBytesVisitor {
            type Value = Vec<u8>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a byte slice or sequence of bytes")
            }

            fn visit_bytes<E: serde::de::Error>(self, v: &[u8]) -> Result<Self::Value, E> {
                Ok(v.to_vec())
            }

            fn visit_byte_buf<E: serde::de::Error>(self, v: Vec<u8>) -> Result<Self::Value, E> {
                Ok(v)
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let cap = seq.size_hint().unwrap_or(0).min(INITIAL_CAP);
                let mut buf = Vec::with_capacity(cap);
                while let Some(byte) = seq.next_element::<u8>()? {
                    buf.push(byte);
                }
                Ok(buf)
            }
        }

        deserializer.deserialize_byte_buf(VecBytesVisitor)
    }
}

/// Atomic state mutation recorded inside a [`WalRecord`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WalOp {
    /// Update the program architecture identifier.
    SetArch(ArchId),
    /// Update the program default endianness.
    SetEndian(Endianness),
    /// Register a new address space.
    AddSpace(SpaceInfo),
    /// Remove an unreferenced address space.
    RemoveSpace(AddressSpaceId),
    /// Insert a new memory segment.
    AddSegment(Segment),
    /// Remove the segment starting at the given address.
    RemoveSegment(Address),
    /// Patch raw bytes starting at `addr`.
    PatchBytes {
        /// Starting address of the patch.
        addr: Address,
        /// Replacement byte payload.
        #[serde(with = "vec_bytes")]
        data: Vec<u8>,
    },
    /// Insert a new type or finalize an opaque forward declaration at `id`.
    PutType {
        /// Explicit type identifier.
        id: TypeId,
        /// Type definition.
        def: TypeDef,
    },
    /// Remove a single unreferenced type.
    RemoveType(TypeId),
    /// Atomically remove a group of types (e.g., a self-referential struct cycle).
    RemoveTypes(Vec<TypeId>),
    /// Insert or replace a symbol.
    PutSymbol(Symbol),
    /// Remove an unreferenced symbol.
    RemoveSymbol(SymbolId),
    /// Insert or replace a function.
    PutFunction(Function),
    /// Remove a function.
    RemoveFunction(FuncId),
    /// Insert or replace an annotation.
    PutAnnotation(Annotation),
    /// Remove an annotation by `(addr, key)`.
    RemoveAnnotation {
        /// Annotated address.
        addr: Address,
        /// Annotation key.
        key: String,
    },
    /// Insert or replace a relocation.
    PutRelocation(Relocation),
    /// Remove a relocation by `(addr, kind)`.
    RemoveRelocation {
        /// Relocation address.
        addr: Address,
        /// Relocation kind string.
        kind: String,
    },
    /// Insert or replace a decoder context paint.
    PutContextPaint(ContextPaint),
    /// Remove a decoder context paint by exact range.
    RemoveContextPaint(AddrRange),
    /// Insert or replace a resolved indirect control-flow edge.
    PutIndirectEdge(IndirectEdge),
    /// Remove a resolved indirect edge.
    RemoveIndirectEdge {
        /// Source instruction address.
        from: Address,
        /// Target address.
        to: Address,
    },
    /// Insert or replace a call-fixup reference.
    PutCallFixup(CallFixupRef),
    /// Remove a call-fixup reference by target address.
    RemoveCallFixup(Address),
}

/// A single committed transaction entry stored in the WAL.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WalRecord {
    /// Post-commit monotonic sequence number (`>= 1`).
    pub seq: u64,
    /// Canonical BLAKE3 digest of the snapshot immediately before this transaction.
    pub parent_digest: [u8; 32],
    /// Canonical BLAKE3 digest of the snapshot immediately after this transaction.
    pub new_digest: [u8; 32],
    /// Ordered list of mutations executed in this transaction.
    pub ops: Vec<WalOp>,
}

/// Encode a single [`WalRecord`] into a framed, BLAKE3-checksummed byte buffer.
pub fn encode_wal_record(record: &WalRecord) -> Result<Vec<u8>, ProgramError> {
    let payload =
        postcard::to_allocvec(record).map_err(|err| ProgramError::WalCodec(err.to_string()))?;
    let payload_len = u32::try_from(payload.len())
        .map_err(|_err| ProgramError::WalCodec("WAL payload exceeds u32::MAX bytes".to_string()))?;
    if payload_len > MAX_WAL_RECORD_BYTES {
        return Err(ProgramError::WalCodec(format!(
            "WAL payload length {payload_len} exceeds limit {MAX_WAL_RECORD_BYTES}"
        )));
    }
    let mut frame = Vec::with_capacity(WAL_HEADER_LEN + payload.len() + WAL_TAG_LEN);
    frame.extend_from_slice(&WAL_MAGIC);
    frame.extend_from_slice(&WAL_VERSION.to_le_bytes());
    frame.extend_from_slice(&payload_len.to_le_bytes());
    frame.extend_from_slice(&payload);
    let tag = blake3::hash(&frame);
    frame.extend_from_slice(tag.as_bytes());
    Ok(frame)
}

/// Result of decoding the valid authenticated prefix of a framed WAL stream.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WalPrefix {
    /// Authenticated, completely decoded [`WalRecord`]s in append order.
    pub records: Vec<WalRecord>,
    /// Byte length of the valid prefix ending after the last complete frame.
    pub valid_bytes: usize,
    /// `true` when the stream ended with a truncated trailing header or payload frame.
    pub truncated_tail: bool,
}

fn decode_wal_stream_inner(
    bytes: &[u8],
    allow_truncated_tail: bool,
) -> Result<WalPrefix, ProgramError> {
    let mut records = Vec::new();
    let mut offset = 0usize;
    while offset < bytes.len() {
        let remaining = bytes.len() - offset;
        if remaining < WAL_HEADER_LEN {
            if !allow_truncated_tail {
                return Err(ProgramError::WalTruncated {
                    offset: offset as u64,
                    expected: WAL_HEADER_LEN as u64,
                    actual: remaining as u64,
                });
            }
            let magic_len = remaining.min(WAL_MAGIC.len());
            if bytes[offset..offset + magic_len] != WAL_MAGIC[..magic_len] {
                return Err(ProgramError::WalCorruption {
                    offset: offset as u64,
                    reason: "invalid WAL magic header".to_string(),
                });
            }
            if remaining >= 6 {
                let version = u16::from_le_bytes([bytes[offset + 4], bytes[offset + 5]]);
                if version != WAL_VERSION {
                    return Err(ProgramError::WalCorruption {
                        offset: offset as u64,
                        reason: format!(
                            "unsupported WAL version {version} (expected {WAL_VERSION})"
                        ),
                    });
                }
            }
            return Ok(WalPrefix {
                records,
                valid_bytes: offset,
                truncated_tail: true,
            });
        }
        let header = &bytes[offset..offset + WAL_HEADER_LEN];
        if header[0..4] != WAL_MAGIC {
            return Err(ProgramError::WalCorruption {
                offset: offset as u64,
                reason: "invalid WAL magic header".to_string(),
            });
        }
        let version = u16::from_le_bytes([header[4], header[5]]);
        if version != WAL_VERSION {
            return Err(ProgramError::WalCorruption {
                offset: offset as u64,
                reason: format!("unsupported WAL version {version} (expected {WAL_VERSION})"),
            });
        }
        let payload_len = u32::from_le_bytes([header[6], header[7], header[8], header[9]]);
        if payload_len > MAX_WAL_RECORD_BYTES {
            return Err(ProgramError::WalCorruption {
                offset: offset as u64,
                reason: format!(
                    "WAL payload length {payload_len} exceeds limit {MAX_WAL_RECORD_BYTES}"
                ),
            });
        }
        let total_frame = WAL_HEADER_LEN as u64 + u64::from(payload_len) + WAL_TAG_LEN as u64;
        if (remaining as u64) < total_frame {
            if !allow_truncated_tail {
                return Err(ProgramError::WalTruncated {
                    offset: offset as u64,
                    expected: total_frame,
                    actual: remaining as u64,
                });
            }
            return Ok(WalPrefix {
                records,
                valid_bytes: offset,
                truncated_tail: true,
            });
        }
        let payload_len_usize = payload_len as usize;
        let payload_start = offset + WAL_HEADER_LEN;
        let payload_end = payload_start + payload_len_usize;
        let tag_end = payload_end + WAL_TAG_LEN;
        let computed = blake3::hash(&bytes[offset..payload_end]);
        let stored_tag = &bytes[payload_end..tag_end];
        if computed.as_bytes() != stored_tag {
            return Err(ProgramError::WalCorruption {
                offset: offset as u64,
                reason: "BLAKE3 checksum mismatch".to_string(),
            });
        }
        let (record, remainder): (WalRecord, &[u8]) =
            postcard::take_from_bytes(&bytes[payload_start..payload_end])
                .map_err(|err| ProgramError::WalCodec(err.to_string()))?;
        if !remainder.is_empty() {
            return Err(ProgramError::WalCorruption {
                offset: offset as u64,
                reason: format!(
                    "WAL frame contains {} trailing unconsumed byte(s)",
                    remainder.len()
                ),
            });
        }
        records.push(record);
        offset = tag_end;
    }
    Ok(WalPrefix {
        records,
        valid_bytes: offset,
        truncated_tail: false,
    })
}

/// Decode and authenticate the longest valid prefix of [`WalRecord`]s from `bytes`.
///
/// Unlike [`decode_wal_stream`], a truncated trailing header or frame sets
/// [`WalPrefix::truncated_tail`] to `true` and returns the preceding authenticated records so
/// crash-recovery callers can safely truncate an interrupted append. Bad magic bytes, unsupported
/// versions, oversized frame lengths, BLAKE3 checksum mismatches, and malformed `postcard`
/// payloads still fail with [`ProgramError::WalCorruption`] or [`ProgramError::WalCodec`].
pub fn decode_wal_stream_prefix(bytes: &[u8]) -> Result<WalPrefix, ProgramError> {
    decode_wal_stream_inner(bytes, true)
}

/// Decode and authenticate every framed [`WalRecord`] from a contiguous byte slice.
///
/// Rejects trailing truncated headers/payloads, bad magic bytes, unsupported versions,
/// oversized length headers, BLAKE3 checksum mismatches, and malformed `postcard` payloads.
pub fn decode_wal_stream(bytes: &[u8]) -> Result<Vec<WalRecord>, ProgramError> {
    decode_wal_stream_inner(bytes, false).map(|prefix| prefix.records)
}

/// Persistence sink interface for [`crate::ProgramDb`] write-ahead log records.
pub trait WalSink: Send + Sync {
    /// Append and durably record a single [`WalRecord`] before the transaction commits.
    fn append(&mut self, record: &WalRecord) -> Result<(), ProgramError>;

    /// Read and validate all records stored in this WAL in append order.
    fn replay(&self) -> Result<Vec<WalRecord>, ProgramError>;

    /// Flush any buffered WAL writes to the underlying storage.
    fn flush(&mut self) -> Result<(), ProgramError> {
        Ok(())
    }
}

/// In-memory framed [`WalSink`] available on all targets (including `wasm32`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MemoryWal {
    frames: Vec<u8>,
}

impl MemoryWal {
    /// Create an empty [`MemoryWal`].
    #[must_use]
    pub const fn new() -> Self {
        Self { frames: Vec::new() }
    }

    /// Construct a [`MemoryWal`] initialized with pre-encoded raw framed bytes.
    #[must_use]
    pub const fn from_raw_bytes(frames: Vec<u8>) -> Self {
        Self { frames }
    }

    /// Return the raw concatenated framed WAL bytes.
    #[must_use]
    pub fn raw_bytes(&self) -> &[u8] {
        &self.frames
    }

    /// Return a mutable handle to the raw framed bytes (useful for corruption testing).
    pub fn raw_bytes_mut(&mut self) -> &mut Vec<u8> {
        &mut self.frames
    }
}

impl WalSink for MemoryWal {
    fn append(&mut self, record: &WalRecord) -> Result<(), ProgramError> {
        let frame = encode_wal_record(record)?;
        self.frames.extend_from_slice(&frame);
        Ok(())
    }

    fn replay(&self) -> Result<Vec<WalRecord>, ProgramError> {
        decode_wal_stream(&self.frames)
    }
}

#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
fn ensure_regular_wal_path(path: &Path, allow_missing: bool) -> Result<(), ProgramError> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(ProgramError::Io(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("refusing to access symlink WAL path: {}", path.display()),
                )));
            }
            if !meta.file_type().is_file() {
                return Err(ProgramError::Io(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("WAL path is not a regular file: {}", path.display()),
                )));
            }
            Ok(())
        }
        Err(err) if allow_missing && err.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(ProgramError::Io(err)),
    }
}

/// File-backed framed [`WalSink`] that flushes and `sync_data`s on every append.
#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
#[derive(Debug)]
pub struct FileWal {
    path: PathBuf,
    file: File,
    max_file_bytes: u64,
}

#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
impl FileWal {
    /// Open or create a WAL file at `path` using the default [`MAX_WAL_FILE_BYTES`] replay cap.
    ///
    /// Rejects symlinks and non-regular files at `path`.
    pub fn open(path: impl Into<PathBuf>) -> Result<Self, ProgramError> {
        Self::open_with_max_bytes(path, MAX_WAL_FILE_BYTES)
    }

    /// Open or create a WAL file at `path` with an explicit `max_file_bytes` replay size cap.
    ///
    /// Rejects symlinks and non-regular files at `path`.
    pub fn open_with_max_bytes(
        path: impl Into<PathBuf>,
        max_file_bytes: u64,
    ) -> Result<Self, ProgramError> {
        let path = path.into();
        ensure_regular_wal_path(&path, true)?;
        let file = OpenOptions::new().create(true).append(true).open(&path)?;
        Ok(Self {
            path,
            file,
            max_file_bytes,
        })
    }

    /// Return the filesystem path backing this WAL.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Return the maximum WAL file size (in bytes) permitted during replay.
    #[must_use]
    pub const fn max_file_bytes(&self) -> u64 {
        self.max_file_bytes
    }

    fn read_bounded_bytes(&self) -> Result<Vec<u8>, ProgramError> {
        ensure_regular_wal_path(&self.path, false)?;
        let file = File::open(&self.path)?;
        let meta = file.metadata()?;
        if !meta.file_type().is_file() {
            return Err(ProgramError::Io(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("WAL path is not a regular file: {}", self.path.display()),
            )));
        }
        let len = meta.len();
        if len > self.max_file_bytes {
            return Err(ProgramError::WalCodec(format!(
                "WAL file length {len} exceeds limit {}",
                self.max_file_bytes
            )));
        }
        let cap = usize::try_from(len).unwrap_or(0).min(16 * 1024 * 1024);
        let mut bytes = Vec::with_capacity(cap);
        let limit = self.max_file_bytes.saturating_add(1);
        file.take(limit).read_to_end(&mut bytes)?;
        if (bytes.len() as u64) > self.max_file_bytes {
            return Err(ProgramError::WalCodec(format!(
                "WAL file length exceeds limit {}",
                self.max_file_bytes
            )));
        }
        Ok(bytes)
    }

    /// Read and validate the longest authenticated prefix of records, tolerating a truncated
    /// trailing frame (while still rejecting checksum/magic/codec corruption).
    pub fn replay_prefix(&self) -> Result<WalPrefix, ProgramError> {
        let bytes = self.read_bounded_bytes()?;
        decode_wal_stream_prefix(&bytes)
    }

    /// Truncate the underlying WAL file to `valid_bytes` and `sync_data` it (used after
    /// [`Self::replay_prefix`] detects an incomplete trailing frame from an interrupted append).
    ///
    /// Rejects symlinks, non-regular files, and `valid_bytes` exceeding the current file length.
    pub fn truncate_to(&mut self, valid_bytes: u64) -> Result<(), ProgramError> {
        ensure_regular_wal_path(&self.path, false)?;
        let rw = OpenOptions::new().write(true).open(&self.path)?;
        let len = rw.metadata()?.len();
        if valid_bytes > len {
            return Err(ProgramError::WalCodec(format!(
                "cannot truncate WAL to {valid_bytes} bytes: file length is {len}"
            )));
        }
        rw.set_len(valid_bytes)?;
        rw.sync_data()?;
        self.file = OpenOptions::new().append(true).open(&self.path)?;
        Ok(())
    }
}

#[cfg(all(feature = "std", not(target_arch = "wasm32")))]
impl WalSink for FileWal {
    fn append(&mut self, record: &WalRecord) -> Result<(), ProgramError> {
        let frame = encode_wal_record(record)?;
        self.file.write_all(&frame)?;
        self.file.flush()?;
        self.file.sync_data()?;
        Ok(())
    }

    fn replay(&self) -> Result<Vec<WalRecord>, ProgramError> {
        let bytes = self.read_bounded_bytes()?;
        decode_wal_stream(&bytes)
    }

    fn flush(&mut self) -> Result<(), ProgramError> {
        self.file.flush()?;
        self.file.sync_data()?;
        Ok(())
    }
}

//! Versioned, single-layer, BLAKE3-checksummed serialization for [`crate::CompiledIsa`].
//!
//! Wire format (v3 — stores flat-arena pre-parsed `.sla` v4 tables directly as bounded
//! little-endian pools with zero zlib layer and a single BLAKE3 frame checksum; v2
//! `postcard` blobs remain accepted read-only for backward compatibility):
//! - 4 bytes magic: `b"GISA"`
//! - 2 bytes little-endian format version (`CACHE_FORMAT_VERSION = 3`; `2` read-only)
//! - 2 bytes little-endian flags ([`FLAG_HAS_COMPILER_ID`]; unknown bits are rejected)
//! - 32 bytes BLAKE3 checksum of header metadata and raw payload
//! - 8 bytes little-endian payload length
//! - v3 payload: `postcard` header (`backend_tag`, `spec_digest`, `exec_only`,
//!   `enable_hot_isa`, `metadata`), 1-byte backend discriminant (`0` = length-prefixed
//!   Wazabin bytes, `1` = flat-arena `CompiledSleighTables`), followed by a
//!   `postcard`-encoded `Option<String>` compiler ID when [`FLAG_HAS_COMPILER_ID`] is set.

use serde::{Deserialize, Serialize};

use crate::error::SleighError;
use crate::isa::IsaMetadata;
use crate::sla_v4::CompiledSleighTables;
use crate::sla_v4::legacy_v2::V2CompiledSleighTables;

/// Magic bytes identifying a serialized Gondeli compiled ISA cache blob.
pub const CACHE_MAGIC: &[u8; 4] = b"GISA";

/// Current binary cache format version (bumped from 2 -> 3 for flat-arena `.sla` v4 tables).
pub const CACHE_FORMAT_VERSION: u16 = 3;

/// Legacy binary cache format version still accepted read-only by `CompiledIsa::from_bytes`.
pub const LEGACY_CACHE_FORMAT_VERSION: u16 = 2;

/// Header flag bit indicating a trailing `postcard`-encoded `Option<String>` compiler ID
/// immediately follows the serialized v2 envelope payload.
pub const FLAG_HAS_COMPILER_ID: u16 = 1 << 0;

const KNOWN_FLAGS: u16 = FLAG_HAS_COMPILER_ID;

/// Maximum accepted cache payload size (128 MiB).
pub const MAX_COMPRESSED_BYTES: u64 = 128 * 1024 * 1024;

/// Maximum accepted decoded cache payload size (256 MiB).
pub const MAX_DECOMPRESSED_BYTES: u64 = 256 * 1024 * 1024;

const HEADER_LEN: usize = 4 + 2 + 2 + 32 + 8;
const BACKEND_KIND_WAZABIN: u8 = 0;
const BACKEND_KIND_SLA_V4: u8 = 1;
const U32_LEN: usize = 4;

/// Borrowed backend payload encoded inline inside a cache envelope without an extra copy.
pub(crate) enum CachedBackendRef<'a> {
    Wazabin(&'a [u8]),
    SlaV4(&'a CompiledSleighTables),
}

/// Owned backend payload decoded from a cache envelope.
pub(crate) enum CachedBackendOwned {
    Wazabin(Vec<u8>),
    SlaV4(Box<CompiledSleighTables>),
}

/// Borrowed envelope serialized by `CompiledIsa::to_bytes`.
pub(crate) struct CachedIsaEnvelopeRef<'a> {
    pub backend_tag: &'a str,
    pub spec_digest: [u8; 32],
    pub exec_only: bool,
    pub enable_hot_isa: bool,
    pub metadata: &'a IsaMetadata,
    pub backend: CachedBackendRef<'a>,
}

/// Owned envelope decoded by `CompiledIsa::from_bytes`.
pub(crate) struct CachedIsaEnvelopeOwned {
    pub backend_tag: String,
    pub spec_digest: [u8; 32],
    pub exec_only: bool,
    pub enable_hot_isa: bool,
    pub metadata: IsaMetadata,
    pub backend: CachedBackendOwned,
}

#[derive(Serialize)]
struct CachedIsaHeaderRef<'a> {
    backend_tag: &'a str,
    spec_digest: [u8; 32],
    exec_only: bool,
    enable_hot_isa: bool,
    metadata: &'a IsaMetadata,
}

#[derive(Deserialize)]
struct CachedIsaHeaderOwned {
    backend_tag: String,
    spec_digest: [u8; 32],
    exec_only: bool,
    enable_hot_isa: bool,
    metadata: IsaMetadata,
}

#[derive(Deserialize)]
#[cfg_attr(test, derive(Serialize))]
pub(crate) enum V2CachedBackendOwned {
    Wazabin(Vec<u8>),
    SlaV4(Box<V2CompiledSleighTables>),
}

#[derive(Deserialize)]
#[cfg_attr(test, derive(Serialize))]
pub(crate) struct V2CachedIsaEnvelopeOwned {
    pub(crate) backend_tag: String,
    pub(crate) spec_digest: [u8; 32],
    pub(crate) exec_only: bool,
    pub(crate) enable_hot_isa: bool,
    pub(crate) metadata: IsaMetadata,
    pub(crate) backend: V2CachedBackendOwned,
}

/// Compiler selector recorded on a `CompiledIsa`, distinguishing legacy `flags == 0` blobs
/// from an explicitly recorded default (`None`) or named compiler ID.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum RecordedCompilerId {
    /// Loaded from a legacy `flags == 0` v2 `.gisa` blob without a compiler-ID trailer.
    Unknown,
    /// Built without an explicit compiler ID (`None`, i.e. language default or direct load).
    Default,
    /// Built with an explicit compiler ID (`Some(id)`).
    Explicit(String),
}

impl RecordedCompilerId {
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn from_option(compiler_id: Option<&str>) -> Self {
        match compiler_id {
            Some(id) => Self::Explicit(id.to_string()),
            None => Self::Default,
        }
    }

    pub(crate) fn as_deref(&self) -> Option<&str> {
        match self {
            Self::Explicit(id) => Some(id.as_str()),
            Self::Unknown | Self::Default => None,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn matches_requested(&self, requested: Option<&str>) -> bool {
        match (self, requested) {
            (Self::Default, None) => true,
            (Self::Explicit(cached), Some(req)) => cached == req,
            (Self::Unknown | Self::Default | Self::Explicit(_), _) => false,
        }
    }
}

/// Decoded cache envelope paired with its recorded compiler-ID provenance.
pub(crate) struct DecodedCacheEnvelope {
    pub envelope: CachedIsaEnvelopeOwned,
    pub compiler_id: RecordedCompilerId,
}

/// Returns `true` if `bytes` begins with a `GISA` header at [`CACHE_FORMAT_VERSION`].
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn is_current_cache_version(bytes: &[u8]) -> bool {
    bytes.len() >= 6
        && &bytes[0..4] == CACHE_MAGIC
        && u16::from_le_bytes([bytes[4], bytes[5]]) == CACHE_FORMAT_VERSION
}

/// Encodes `envelope` into a versioned, single-layer, BLAKE3-authenticated v3 blob.
pub(crate) fn encode_envelope(
    envelope: &CachedIsaEnvelopeRef<'_>,
    compiler_id: &RecordedCompilerId,
) -> Result<Vec<u8>, SleighError> {
    let mut out = vec![0u8; HEADER_LEN];
    let header = CachedIsaHeaderRef {
        backend_tag: envelope.backend_tag,
        spec_digest: envelope.spec_digest,
        exec_only: envelope.exec_only,
        enable_hot_isa: envelope.enable_hot_isa,
        metadata: envelope.metadata,
    };
    out = postcard::to_extend(&header, out)
        .map_err(|err| SleighError::Cache(format!("failed to serialize envelope: {err}")))?;
    match envelope.backend {
        CachedBackendRef::Wazabin(raw) => {
            let raw_len = u32::try_from(raw.len()).map_err(|err| {
                SleighError::Cache(format!("wazabin backend length overflow: {err}"))
            })?;
            out.reserve(1 + U32_LEN + raw.len());
            out.push(BACKEND_KIND_WAZABIN);
            out.extend_from_slice(&raw_len.to_le_bytes());
            out.extend_from_slice(raw);
        }
        CachedBackendRef::SlaV4(tables) => {
            out.push(BACKEND_KIND_SLA_V4);
            tables.encode_v3(&mut out)?;
        }
    }
    let flags = match compiler_id {
        RecordedCompilerId::Unknown => 0u16,
        RecordedCompilerId::Default => {
            out = postcard::to_extend(&None::<&str>, out).map_err(|err| {
                SleighError::Cache(format!("failed to serialize compiler_id trailer: {err}"))
            })?;
            FLAG_HAS_COMPILER_ID
        }
        RecordedCompilerId::Explicit(id) => {
            out = postcard::to_extend(&Some(id.as_str()), out).map_err(|err| {
                SleighError::Cache(format!("failed to serialize compiler_id trailer: {err}"))
            })?;
            FLAG_HAS_COMPILER_ID
        }
    };

    let payload = &out[HEADER_LEN..];
    let len_u64 = u64::try_from(payload.len())
        .map_err(|err| SleighError::Cache(format!("payload length overflow: {err}")))?;
    if len_u64 > MAX_COMPRESSED_BYTES {
        return Err(SleighError::Cache(format!(
            "cache payload length {len_u64} exceeds limit {MAX_COMPRESSED_BYTES}"
        )));
    }
    let checksum = compute_frame_checksum(CACHE_FORMAT_VERSION, flags, len_u64, payload);

    out[0..4].copy_from_slice(CACHE_MAGIC);
    out[4..6].copy_from_slice(&CACHE_FORMAT_VERSION.to_le_bytes());
    out[6..8].copy_from_slice(&flags.to_le_bytes());
    out[8..40].copy_from_slice(&checksum);
    out[40..48].copy_from_slice(&len_u64.to_le_bytes());
    Ok(out)
}

/// Verifies framing and single BLAKE3 checksum, then decodes a cached ISA blob directly.
pub(crate) fn decode_envelope(bytes: &[u8]) -> Result<DecodedCacheEnvelope, SleighError> {
    if bytes.len() < HEADER_LEN {
        return Err(SleighError::Cache(format!(
            "truncated cache blob: {} bytes (need at least {HEADER_LEN})",
            bytes.len()
        )));
    }
    if &bytes[0..4] != CACHE_MAGIC {
        return Err(SleighError::Cache("invalid cache magic header".to_string()));
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != CACHE_FORMAT_VERSION && version != LEGACY_CACHE_FORMAT_VERSION {
        return Err(SleighError::Cache(format!(
            "unsupported cache format version {version} (expected {CACHE_FORMAT_VERSION} or {LEGACY_CACHE_FORMAT_VERSION})"
        )));
    }
    let flags = u16::from_le_bytes([bytes[6], bytes[7]]);
    if (flags & !KNOWN_FLAGS) != 0 {
        return Err(SleighError::Cache(format!(
            "unsupported cache header flags: {flags:#06x}"
        )));
    }
    let expected_hash = &bytes[8..40];
    let payload_len = u64::from_le_bytes([
        bytes[40], bytes[41], bytes[42], bytes[43], bytes[44], bytes[45], bytes[46], bytes[47],
    ]);
    let limit = MAX_COMPRESSED_BYTES.min(MAX_DECOMPRESSED_BYTES);
    if payload_len > limit {
        return Err(SleighError::Cache(format!(
            "cache payload length {payload_len} exceeds limit {limit}"
        )));
    }
    let payload = &bytes[HEADER_LEN..];
    if payload.len() as u64 != payload_len {
        return Err(SleighError::Cache(format!(
            "cache payload length mismatch: header says {payload_len}, actual {}",
            payload.len()
        )));
    }
    let actual_hash = compute_frame_checksum(version, flags, payload_len, payload);
    if actual_hash.as_slice() != expected_hash {
        return Err(SleighError::Cache(
            "cache BLAKE3 checksum mismatch (corrupted blob)".to_string(),
        ));
    }

    let decoded_payload = if version == CACHE_FORMAT_VERSION {
        decode_v3_payload(payload)?
    } else {
        decode_v2_payload(payload)?
    };
    let envelope = decoded_payload.envelope;
    let mut trailing = decoded_payload.trailing;
    let compiler_id = if (flags & FLAG_HAS_COMPILER_ID) != 0 {
        let (cid, rest): (Option<String>, &[u8]) =
            postcard::take_from_bytes(trailing).map_err(|err| {
                SleighError::Cache(format!("failed to deserialize compiler_id trailer: {err}"))
            })?;
        trailing = rest;
        match cid {
            Some(id) => RecordedCompilerId::Explicit(id),
            None => RecordedCompilerId::Default,
        }
    } else {
        RecordedCompilerId::Unknown
    };
    if !trailing.is_empty() {
        return Err(SleighError::Cache(format!(
            "unexpected {} trailing byte(s) in cache envelope",
            trailing.len()
        )));
    }
    Ok(DecodedCacheEnvelope {
        envelope,
        compiler_id,
    })
}

struct DecodedPayload<'a> {
    envelope: CachedIsaEnvelopeOwned,
    trailing: &'a [u8],
}

fn decode_v3_payload(payload: &[u8]) -> Result<DecodedPayload<'_>, SleighError> {
    let (hdr, rest): (CachedIsaHeaderOwned, &[u8]) = postcard::take_from_bytes(payload)
        .map_err(|err| SleighError::Cache(format!("failed to deserialize envelope: {err}")))?;
    let Some((&kind, body)) = rest.split_first() else {
        return Err(SleighError::Cache(
            "truncated cache envelope: missing backend discriminant".to_string(),
        ));
    };
    let (backend, trailing) = match kind {
        BACKEND_KIND_WAZABIN => {
            if body.len() < U32_LEN {
                return Err(SleighError::Cache(
                    "truncated wazabin backend length in cache envelope".to_string(),
                ));
            }
            let len = u32::from_le_bytes([body[0], body[1], body[2], body[3]]) as usize;
            let after_len = &body[U32_LEN..];
            if after_len.len() < len {
                return Err(SleighError::Cache(format!(
                    "truncated wazabin backend payload: need {len}, have {}",
                    after_len.len()
                )));
            }
            (
                CachedBackendOwned::Wazabin(after_len[..len].to_vec()),
                &after_len[len..],
            )
        }
        BACKEND_KIND_SLA_V4 => {
            let decoded = CompiledSleighTables::decode_v3(body)?;
            (
                CachedBackendOwned::SlaV4(Box::new(decoded.tables)),
                decoded.rest,
            )
        }
        other => {
            return Err(SleighError::Cache(format!(
                "unsupported cache backend discriminant {other}"
            )));
        }
    };
    Ok(DecodedPayload {
        envelope: CachedIsaEnvelopeOwned {
            backend_tag: hdr.backend_tag,
            spec_digest: hdr.spec_digest,
            exec_only: hdr.exec_only,
            enable_hot_isa: hdr.enable_hot_isa,
            metadata: hdr.metadata,
            backend,
        },
        trailing,
    })
}

fn decode_v2_payload(payload: &[u8]) -> Result<DecodedPayload<'_>, SleighError> {
    let (v2, trailing): (V2CachedIsaEnvelopeOwned, &[u8]) = postcard::take_from_bytes(payload)
        .map_err(|err| SleighError::Cache(format!("failed to deserialize v2 envelope: {err}")))?;
    let backend = match v2.backend {
        V2CachedBackendOwned::Wazabin(raw) => CachedBackendOwned::Wazabin(raw),
        V2CachedBackendOwned::SlaV4(tables) => {
            CachedBackendOwned::SlaV4(Box::new(tables.into_tables()?))
        }
    };
    Ok(DecodedPayload {
        envelope: CachedIsaEnvelopeOwned {
            backend_tag: v2.backend_tag,
            spec_digest: v2.spec_digest,
            exec_only: v2.exec_only,
            enable_hot_isa: v2.enable_hot_isa,
            metadata: v2.metadata,
            backend,
        },
        trailing,
    })
}

pub(crate) fn compute_frame_checksum(
    version: u16,
    flags: u16,
    payload_len: u64,
    payload: &[u8],
) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(CACHE_MAGIC);
    hasher.update(&version.to_le_bytes());
    hasher.update(&flags.to_le_bytes());
    hasher.update(&payload_len.to_le_bytes());
    hasher.update(payload);
    *hasher.finalize().as_bytes()
}

/// Computes the canonical 256-bit `spec_digest` over backend fingerprint, sorted
/// architectural metadata, and overlay digest.
pub(crate) fn compute_spec_digest(
    backend_tag: &str,
    backend_fingerprint: &[u8; 32],
    metadata: &IsaMetadata,
) -> Result<[u8; 32], SleighError> {
    let meta_bytes = postcard::to_allocvec(metadata).map_err(|err| {
        SleighError::Cache(format!("failed to encode metadata for digest: {err}"))
    })?;
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"gndli-sleigh-spec-digest-v1\0");
    hasher.update(&(backend_tag.len() as u64).to_le_bytes());
    hasher.update(backend_tag.as_bytes());
    hasher.update(backend_fingerprint);
    hasher.update(&metadata.overlay.digest());
    hasher.update(&(meta_bytes.len() as u64).to_le_bytes());
    hasher.update(&meta_bytes);
    Ok(*hasher.finalize().as_bytes())
}

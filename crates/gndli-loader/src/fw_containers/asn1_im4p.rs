// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room ASN.1 DER `IM4P` image-payload container parser and bounded `complzss` LZSS
//! decompressor.
//!
//! Strictly enforces definite-length canonical DER (rejecting indefinite-length BER, non-minimal
//! length encodings, integer overflows, and payloads exceeding [`MAX_LZSS_OUT`] = 256 MiB).
//! `complzss` decompression reuses [`crate::upx::adler32_update`] for checksum verification and
//! avoids upfront allocation of untrusted declared output sizes.

use serde::{Deserialize, Serialize};

use crate::error::LoaderError;
use crate::fw_containers::{fw_err, read_u32_be};
use crate::upx::adler32_update;

/// Maximum uncompressed payload or `IM4P` payload length accepted (256 MiB).
pub const MAX_LZSS_OUT: usize = 256 * 1024 * 1024;

/// 8-byte ASCII magic header of a `complzss` stream (`"complzss"`).
pub const COMPLZSS_MAGIC: &[u8; 8] = b"complzss";

/// Fixed byte length of the `complzss` binary header (`0x180` = 384 bytes).
pub const COMPLZSS_HEADER_LEN: usize = 0x180;

/// ASN.1 universal tag for `OCTET STRING`.
const TAG_OCTET_STRING: u8 = 0x04;

/// ASN.1 universal tag for `IA5String`.
const TAG_IA5_STRING: u8 = 0x16;

/// ASN.1 universal constructed tag for `SEQUENCE`.
const TAG_SEQUENCE: u8 = 0x30;

/// Maximum trailing DER elements inspected inside an `IM4P` outer sequence.
const MAX_IM4P_EXTRA_ELEMENTS: usize = 16;

/// Maximum byte length accepted for the `IM4P` `type` and `description` IA5Strings.
const MAX_IM4P_STRING_LEN: usize = 4096;

/// Initial cap on upfront `Vec::with_capacity` when decompressing `complzss` (1 MiB).
const MAX_INITIAL_LZSS_CAP: usize = 1024 * 1024;

/// Classic LZSS ring-buffer size (`N = 4096`).
const LZSS_RING_SIZE: usize = 4096;

/// Classic LZSS ring-buffer wrap mask (`N - 1`).
const LZSS_RING_MASK: usize = LZSS_RING_SIZE - 1;

/// Classic LZSS upper match length (`F = 18`).
const LZSS_MAX_MATCH: usize = 18;

/// Classic LZSS match threshold (minimum emitted match length is `THRESHOLD + 1 = 3`).
const LZSS_THRESHOLD: usize = 2;

/// Classic LZSS initial write cursor (`N - F = 4078`).
const LZSS_INIT_POS: usize = LZSS_RING_SIZE - LZSS_MAX_MATCH;

/// Parsed ASN.1 DER `IM4P` container borrowing its payload slice from the input buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Im4pImage<'a> {
    /// Four-character (or short ASCII) payload type identifier (second `IA5String`).
    pub payload_type: String,
    /// Human-readable ASCII payload description (third `IA5String`).
    pub description: String,
    /// Byte offset of the payload `OCTET STRING` content inside the input buffer.
    pub payload_offset: usize,
    /// Raw payload bytes (possibly compressed with `complzss`).
    pub payload: &'a [u8],
    /// `true` when `payload` begins with [`COMPLZSS_MAGIC`].
    pub is_complzss: bool,
    /// Number of validated optional trailing DER elements (e.g., keybag or compression info).
    pub extra_element_count: usize,
}

/// Owned, serializable summary of an ASN.1 DER `IM4P` container.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Im4pMetadata {
    /// Payload type identifier.
    pub payload_type: String,
    /// Payload description string.
    pub description: String,
    /// Byte offset of the payload `OCTET STRING` content in the input buffer.
    pub payload_offset: usize,
    /// Payload byte length.
    pub payload_len: usize,
    /// `true` when the payload begins with [`COMPLZSS_MAGIC`].
    pub is_complzss: bool,
    /// Number of validated optional trailing DER elements inside the outer sequence.
    pub extra_element_count: usize,
}

/// Parsed 384-byte `complzss` stream header.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComplzssHeader {
    /// Expected Adler-32 checksum of the uncompressed payload.
    pub adler32: u32,
    /// Declared uncompressed byte length.
    pub uncompressed_size: u32,
    /// Declared compressed bitstream byte length (immediately following the 384-byte header).
    pub compressed_size: u32,
    /// Format version word (must be `1`).
    pub version: u32,
}

struct DerTlv<'a> {
    tag: u8,
    value_offset: usize,
    value: &'a [u8],
    next_offset: usize,
}

/// Fast check whether `bytes` begins with a DER `SEQUENCE` whose first element is `"IM4P"`.
#[must_use]
pub fn looks_like_im4p(bytes: &[u8]) -> bool {
    let Ok(outer) = read_der_tlv(bytes, 0) else {
        return false;
    };
    if outer.tag != TAG_SEQUENCE {
        return false;
    }
    let Ok(magic) = read_der_tlv(bytes, outer.value_offset) else {
        return false;
    };
    magic.next_offset <= outer.next_offset && magic.tag == TAG_IA5_STRING && magic.value == b"IM4P"
}

/// Fast check whether `bytes` begins with the 8-byte `complzss` magic and full header length.
#[must_use]
pub fn looks_like_complzss(bytes: &[u8]) -> bool {
    bytes.len() >= COMPLZSS_HEADER_LEN && bytes.starts_with(COMPLZSS_MAGIC)
}

/// Parse an ASN.1 DER `IM4P` container from `bytes`.
///
/// Expected structure:
/// `SEQUENCE { IA5String "IM4P", IA5String type, IA5String desc, OCTET STRING payload, ... }`.
/// Rejects indefinite-length BER, non-minimal DER lengths, non-ASCII `IA5String` contents,
/// trailing bytes outside the outer `SEQUENCE`, and payloads exceeding [`MAX_LZSS_OUT`].
pub fn parse_im4p(bytes: &[u8]) -> Result<Im4pImage<'_>, LoaderError> {
    if bytes.is_empty() {
        return Err(fw_err("IM4P input is empty"));
    }
    let outer = read_der_tlv(bytes, 0)?;
    if outer.tag != TAG_SEQUENCE {
        return Err(fw_err(format!(
            "IM4P outer tag must be SEQUENCE (0x30), got {:#04x}",
            outer.tag
        )));
    }
    if outer.next_offset != bytes.len() {
        return Err(fw_err(format!(
            "IM4P contains {} trailing byte(s) after outer SEQUENCE",
            bytes.len() - outer.next_offset
        )));
    }
    let seq_end = outer.next_offset;
    let mut pos = outer.value_offset;

    let magic = read_der_tlv_bounded(bytes, pos, seq_end)?;
    let magic_str = decode_ia5(&magic, "IM4P magic")?;
    if magic_str != "IM4P" {
        return Err(fw_err(format!(
            "IM4P magic mismatch: expected `IM4P`, got `{magic_str}`"
        )));
    }
    pos = magic.next_offset;

    let kind_tlv = read_der_tlv_bounded(bytes, pos, seq_end)?;
    let payload_type = decode_ia5(&kind_tlv, "IM4P type")?.to_string();
    if payload_type.is_empty() {
        return Err(fw_err("IM4P type IA5String must be non-empty"));
    }
    pos = kind_tlv.next_offset;

    let desc_tlv = read_der_tlv_bounded(bytes, pos, seq_end)?;
    let description = decode_ia5(&desc_tlv, "IM4P description")?.to_string();
    pos = desc_tlv.next_offset;

    let payload_tlv = read_der_tlv_bounded(bytes, pos, seq_end)?;
    if payload_tlv.tag != TAG_OCTET_STRING {
        return Err(fw_err(format!(
            "IM4P payload must be OCTET STRING (0x04), got {:#04x}",
            payload_tlv.tag
        )));
    }
    if payload_tlv.value.len() > MAX_LZSS_OUT {
        return Err(fw_err(format!(
            "IM4P payload length {} exceeds limit {MAX_LZSS_OUT}",
            payload_tlv.value.len()
        )));
    }
    pos = payload_tlv.next_offset;

    let mut extra_element_count = 0usize;
    while pos < seq_end {
        if extra_element_count >= MAX_IM4P_EXTRA_ELEMENTS {
            return Err(fw_err(format!(
                "IM4P trailing element count exceeds limit {MAX_IM4P_EXTRA_ELEMENTS}"
            )));
        }
        let extra = read_der_tlv_bounded(bytes, pos, seq_end)?;
        pos = extra.next_offset;
        extra_element_count += 1;
    }

    Ok(Im4pImage {
        payload_type,
        description,
        payload_offset: payload_tlv.value_offset,
        payload: payload_tlv.value,
        is_complzss: payload_tlv.value.starts_with(COMPLZSS_MAGIC),
        extra_element_count,
    })
}

/// Parse owned [`Im4pMetadata`] from `bytes`.
pub fn parse_im4p_metadata(bytes: &[u8]) -> Result<Im4pMetadata, LoaderError> {
    let img = parse_im4p(bytes)?;
    Ok(Im4pMetadata {
        payload_type: img.payload_type,
        description: img.description,
        payload_offset: img.payload_offset,
        payload_len: img.payload.len(),
        is_complzss: img.is_complzss,
        extra_element_count: img.extra_element_count,
    })
}

/// Parse and validate the 384-byte `complzss` header without decompressing its payload.
pub fn parse_complzss_header(bytes: &[u8]) -> Result<ComplzssHeader, LoaderError> {
    if bytes.len() < COMPLZSS_HEADER_LEN {
        return Err(fw_err(format!(
            "complzss header truncated (need {COMPLZSS_HEADER_LEN} bytes, got {})",
            bytes.len()
        )));
    }
    if !bytes.starts_with(COMPLZSS_MAGIC) {
        return Err(fw_err("invalid complzss magic (expected `complzss`)"));
    }
    let adler32 = read_u32_be(bytes, 8)?;
    let uncompressed_size = read_u32_be(bytes, 12)?;
    let compressed_size = read_u32_be(bytes, 16)?;
    let version = read_u32_be(bytes, 20)?;
    if version != 1 {
        return Err(fw_err(format!(
            "unsupported complzss version {version} (expected 1)"
        )));
    }
    let end = COMPLZSS_HEADER_LEN
        .checked_add(compressed_size as usize)
        .ok_or_else(|| LoaderError::AddressOverflow {
            context: "computing complzss compressed stream end".to_string(),
        })?;
    if end > bytes.len() {
        return Err(fw_err(format!(
            "complzss stream truncated: header declares {compressed_size} compressed bytes, only {} available",
            bytes.len() - COMPLZSS_HEADER_LEN
        )));
    }
    Ok(ComplzssHeader {
        adler32,
        uncompressed_size,
        compressed_size,
        version,
    })
}

/// Decompress a `complzss` LZSS stream up to [`MAX_LZSS_OUT`] (256 MiB) and verify Adler-32.
pub fn decompress_complzss(bytes: &[u8]) -> Result<Vec<u8>, LoaderError> {
    decompress_complzss_bounded(bytes, MAX_LZSS_OUT)
}

/// Decompress a `complzss` LZSS stream up to `max_out.min(MAX_LZSS_OUT)` and verify Adler-32.
pub fn decompress_complzss_bounded(bytes: &[u8], max_out: usize) -> Result<Vec<u8>, LoaderError> {
    let cap = max_out.min(MAX_LZSS_OUT);
    let hdr = parse_complzss_header(bytes)?;
    let expected = hdr.uncompressed_size as usize;
    if expected > cap {
        return Err(fw_err(format!(
            "complzss declared uncompressed size {expected} exceeds cap {cap}"
        )));
    }
    let comp_len = hdr.compressed_size as usize;
    let src = &bytes[COMPLZSS_HEADER_LEN..COMPLZSS_HEADER_LEN + comp_len];
    let init_cap = expected
        .min(comp_len.saturating_mul(4))
        .min(MAX_INITIAL_LZSS_CAP);
    let mut out = Vec::with_capacity(init_cap);
    let mut ring = vec![b' '; LZSS_RING_SIZE];
    let mut r = LZSS_INIT_POS;
    let mut src_pos = 0usize;
    let mut flags = 0u32;

    while out.len() < expected && src_pos < src.len() {
        flags >>= 1;
        if (flags & 0x100) == 0 {
            flags = u32::from(src[src_pos]) | 0xff00;
            src_pos += 1;
            if src_pos >= src.len() {
                break;
            }
        }
        if (flags & 1) != 0 {
            let literal = src[src_pos];
            src_pos += 1;
            out.push(literal);
            ring[r] = literal;
            r = (r + 1) & LZSS_RING_MASK;
        } else {
            if src_pos + 1 >= src.len() {
                return Err(fw_err("complzss stream truncated inside LZSS match pair"));
            }
            let lo = usize::from(src[src_pos]);
            let hi = usize::from(src[src_pos + 1]);
            src_pos += 2;
            let match_pos = lo | ((hi & 0xf0) << 4);
            let match_len = (hi & 0x0f) + LZSS_THRESHOLD + 1;
            debug_assert!(match_len <= LZSS_MAX_MATCH);
            if out.len().saturating_add(match_len) > expected {
                return Err(fw_err(format!(
                    "complzss LZSS output overflows declared uncompressed size {expected}"
                )));
            }
            for step in 0..match_len {
                let c = ring[(match_pos + step) & LZSS_RING_MASK];
                out.push(c);
                ring[r] = c;
                r = (r + 1) & LZSS_RING_MASK;
            }
        }
    }

    if out.len() != expected {
        return Err(fw_err(format!(
            "complzss decompressed length {} disagrees with header {}",
            out.len(),
            expected
        )));
    }
    let actual_adler = adler32_update(1, &out);
    if actual_adler != hdr.adler32 {
        return Err(fw_err(format!(
            "complzss Adler-32 mismatch: expected {:#010x}, got {actual_adler:#010x}",
            hdr.adler32
        )));
    }
    Ok(out)
}

fn read_der_tlv(bytes: &[u8], offset: usize) -> Result<DerTlv<'_>, LoaderError> {
    read_der_tlv_bounded(bytes, offset, bytes.len())
}

fn read_der_tlv_bounded(
    bytes: &[u8],
    offset: usize,
    limit: usize,
) -> Result<DerTlv<'_>, LoaderError> {
    if offset >= limit {
        return Err(fw_err("DER element truncated before tag"));
    }
    let tag = bytes[offset];
    if (tag & 0x1f) == 0x1f {
        return Err(fw_err("high-tag-number ASN.1 encoding is not supported"));
    }
    let len_off = offset + 1;
    if len_off >= limit {
        return Err(fw_err("DER element truncated before length byte"));
    }
    let first = bytes[len_off];
    if first == 0x80 {
        return Err(fw_err("indefinite-length BER encoding is rejected in DER"));
    }
    if first == 0xff {
        return Err(fw_err("reserved DER length octet 0xff is invalid"));
    }
    let (value_offset, len) = if first < 0x80 {
        (len_off + 1, usize::from(first))
    } else {
        let count = usize::from(first & 0x7f);
        if count == 0 || count > 4 {
            return Err(fw_err(format!(
                "DER length uses {count} octets (must be 1..=4)"
            )));
        }
        let val_start =
            len_off
                .checked_add(1 + count)
                .ok_or_else(|| LoaderError::AddressOverflow {
                    context: "computing DER value offset".to_string(),
                })?;
        if val_start > limit {
            return Err(fw_err("DER long-form length truncated"));
        }
        if bytes[len_off + 1] == 0 {
            return Err(fw_err("non-minimal DER length encoding (leading zero)"));
        }
        let mut acc = 0usize;
        for &b in &bytes[len_off + 1..val_start] {
            acc = (acc << 8) | usize::from(b);
        }
        if acc < 0x80 {
            return Err(fw_err(
                "non-minimal DER length encoding (expected short form)",
            ));
        }
        (val_start, acc)
    };
    if len > MAX_LZSS_OUT && tag != TAG_SEQUENCE {
        return Err(fw_err(format!(
            "DER element length {len} exceeds maximum {MAX_LZSS_OUT}"
        )));
    }
    let next_offset =
        value_offset
            .checked_add(len)
            .ok_or_else(|| LoaderError::AddressOverflow {
                context: "computing DER element end offset".to_string(),
            })?;
    if next_offset > limit {
        return Err(fw_err(format!(
            "DER element [{value_offset:#x}, {next_offset:#x}) exceeds container bound {limit:#x}"
        )));
    }
    Ok(DerTlv {
        tag,
        value_offset,
        value: &bytes[value_offset..next_offset],
        next_offset,
    })
}

fn decode_ia5<'a>(tlv: &DerTlv<'a>, label: &str) -> Result<&'a str, LoaderError> {
    if tlv.tag != TAG_IA5_STRING {
        return Err(fw_err(format!(
            "{label} must be IA5String (0x16), got {:#04x}",
            tlv.tag
        )));
    }
    if tlv.value.len() > MAX_IM4P_STRING_LEN {
        return Err(fw_err(format!(
            "{label} length {} exceeds limit {MAX_IM4P_STRING_LEN}",
            tlv.value.len()
        )));
    }
    if !tlv.value.is_ascii() {
        return Err(fw_err(format!("{label} contains non-ASCII byte")));
    }
    std::str::from_utf8(tlv.value)
        .map_err(|err| fw_err(format!("{label} is not valid UTF-8: {err}")))
}

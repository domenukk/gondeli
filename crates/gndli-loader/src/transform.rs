//! Composable `PayloadTransform` chains and firmware container extractors.
//!
//! All stages are strictly bounds-checked, `#![forbid(unsafe_code)]`, `wasm32-unknown-unknown`-clean,
//! and capped at [`MAX_TRANSFORM_BYTES`] (128 MiB) to guard against decompression/expansion bombs.

use std::io::Read;

use flate2::read::{GzDecoder, ZlibDecoder};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::base_find::{parse_ihex_with_data, parse_srec_with_data};
use crate::bps::crc32;
use crate::error::LoaderError;
use crate::fit::extract_fit_image;
use crate::fw_containers::parse_uf2;
use crate::upx::unpack_upx;

fn terr(msg: impl Into<String>) -> LoaderError {
    LoaderError::Transform(msg.into())
}

/// Maximum output buffer size (128 MiB).
pub const MAX_TRANSFORM_BYTES: usize = 128 * 1024 * 1024;
const UIMAGE_MAGIC: u32 = 0x2705_1956;
const UIMAGE_HEADER_LEN: usize = 64;
const ESP_IDF_MAGIC: u8 = 0xe9;
const ESP_IDF_HEADER_LEN: usize = 24;
const ESP_IDF_SEG_HEADER_LEN: usize = 8;

/// Single stage in a composable binary payload decoding pipeline.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PayloadTransform {
    /// Unpack a UPX-compressed binary (NRV2B/2D/2E) via [`unpack_upx`].
    UpxUnpack,
    /// XOR bytes cyclically with the provided non-empty repeating key.
    XorDecode(Vec<u8>),
    /// Inflate a zlib-wrapped (RFC 1950) stream, rejecting outputs exceeding `max_bytes`
    /// (clamped to [`MAX_TRANSFORM_BYTES`]).
    ZlibInflate {
        /// Maximum allowed uncompressed output length in bytes.
        max_bytes: usize,
    },
    /// Extract a contiguous slice `bytes[offset..offset + len]`.
    Slice {
        /// Starting byte offset.
        offset: usize,
        /// Exact byte length to extract.
        len: usize,
    },
    /// Parse an Intel HEX image and emit its concatenated decoded payload bytes.
    IhexDecode,
    /// Parse a Motorola S-Record image and emit its concatenated decoded payload bytes.
    SrecDecode,
    /// Decode a Microsoft UF2 firmware image (512-byte blocks) into contiguous flash payload bytes.
    Uf2Decode,
    /// Verify and strip a 64-byte legacy U-Boot `uImage` header, returning its payload bytes.
    UimageStrip,
    /// Parse an ESP-IDF image header and concatenate its verified segment payload bytes.
    EspIdfExtract,
    /// Inflate a gzip-wrapped (RFC 1952) stream, rejecting outputs exceeding `max_bytes`
    /// (clamped to [`MAX_TRANSFORM_BYTES`]).
    GzipInflate {
        /// Maximum allowed uncompressed output length in bytes.
        max_bytes: usize,
    },
    /// Parse a U-Boot FIT (FDT) image and extract either `image_name` or the primary subimage
    /// (verifying attached `sha256` / `crc32` hash nodes).
    FitExtract {
        /// Optional subimage name under `/images/<name>` (`None` selects kernel/firmware/first).
        image_name: Option<String>,
    },
}

/// Metadata parsed from a 64-byte legacy U-Boot `uImage` header.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UimageHeader {
    /// Payload size in bytes (`ih_size`).
    pub data_size: u32,
    /// Load address in RAM (`ih_load`).
    pub load_addr: u32,
    /// Entry point address (`ih_ep`).
    pub entry_point: u32,
    /// Operating system identifier (`ih_os`).
    pub os: u8,
    /// CPU architecture identifier (`ih_arch`).
    pub arch: u8,
    /// Image type (`ih_type`).
    pub image_type: u8,
    /// Compression type (`ih_comp`).
    pub compression: u8,
    /// Image name (trimmed at first NUL byte, UTF-8 lossy).
    pub name: String,
    /// Payload CRC32 stored in the header (`ih_dcrc`).
    pub data_crc: u32,
}

/// Metadata parsed from an ESP-IDF firmware image header and its segment descriptors.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EspIdfInfo {
    /// Number of declared segments.
    pub segment_count: u8,
    /// Declared 32-bit entry point virtual address.
    pub entry_addr: u32,
    /// Chip identifier (`chip_id` at offset 12, little-endian).
    pub chip_id: u16,
    /// Whether the image appends a SHA-256 digest after the XOR checksum (`hash_appended == 1`).
    pub hash_appended: bool,
    /// Ordered `(load_addr, data_len)` pairs for each segment.
    pub segments: Vec<(u32, u32)>,
}

/// Apply `transforms` sequentially to `bytes`, returning the final payload.
///
/// Every intermediate and final buffer is strictly bounded by [`MAX_TRANSFORM_BYTES`].
pub fn apply_transform_chain(
    bytes: &[u8],
    transforms: &[PayloadTransform],
) -> Result<Vec<u8>, LoaderError> {
    if bytes.len() > MAX_TRANSFORM_BYTES {
        return Err(terr("input payload exceeds MAX_TRANSFORM_BYTES"));
    }
    let mut current = bytes.to_vec();
    for step in transforms {
        current = apply_transform(&current, step)?;
        if current.len() > MAX_TRANSFORM_BYTES {
            return Err(terr("transform output exceeds MAX_TRANSFORM_BYTES"));
        }
    }
    Ok(current)
}

/// Apply a single [`PayloadTransform`] step to `bytes`.
pub fn apply_transform(bytes: &[u8], transform: &PayloadTransform) -> Result<Vec<u8>, LoaderError> {
    match transform {
        PayloadTransform::UpxUnpack => {
            let unpacked = unpack_upx(bytes)?;
            if unpacked.bytes.len() > MAX_TRANSFORM_BYTES {
                return Err(terr("UPX output exceeds MAX_TRANSFORM_BYTES"));
            }
            Ok(unpacked.bytes)
        }
        PayloadTransform::XorDecode(key) => {
            if key.is_empty() {
                return Err(terr("XorDecode requires a non-empty key"));
            }
            Ok(bytes
                .iter()
                .enumerate()
                .map(|(i, &b)| b ^ key[i % key.len()])
                .collect())
        }
        PayloadTransform::ZlibInflate { max_bytes } => {
            inflate_zlib_bounded(bytes, (*max_bytes).min(MAX_TRANSFORM_BYTES))
        }
        PayloadTransform::Slice { offset, len } => {
            if *len > MAX_TRANSFORM_BYTES {
                return Err(terr("Slice length exceeds MAX_TRANSFORM_BYTES"));
            }
            let end = offset
                .checked_add(*len)
                .ok_or_else(|| terr("Slice overflow"))?;
            let slice = bytes
                .get(*offset..end)
                .ok_or_else(|| terr("Slice out of bounds"))?;
            Ok(slice.to_vec())
        }
        PayloadTransform::IhexDecode => {
            let text = std::str::from_utf8(bytes)
                .map_err(|err| LoaderError::Transform(format!("IHEX is not valid UTF-8: {err}")))?;
            let parsed = parse_ihex_with_data(text)?;
            Ok(parsed.data)
        }
        PayloadTransform::SrecDecode => {
            let text = std::str::from_utf8(bytes)
                .map_err(|err| LoaderError::Transform(format!("SREC is not valid UTF-8: {err}")))?;
            let parsed = parse_srec_with_data(text)?;
            Ok(parsed.data)
        }
        PayloadTransform::Uf2Decode => decode_uf2(bytes).map(|(_base, data)| data),
        PayloadTransform::UimageStrip => parse_uimage(bytes).map(|(_hdr, data)| data.to_vec()),
        PayloadTransform::EspIdfExtract => parse_esp_idf(bytes).map(|(_info, data)| data),
        PayloadTransform::GzipInflate { max_bytes } => {
            inflate_gzip_bounded(bytes, (*max_bytes).min(MAX_TRANSFORM_BYTES))
        }
        PayloadTransform::FitExtract { image_name } => {
            extract_fit_image(bytes, image_name.as_deref()).map(|(_sub, data)| data)
        }
    }
}

fn inflate_zlib_bounded(bytes: &[u8], cap: usize) -> Result<Vec<u8>, LoaderError> {
    inflate_reader_bounded(ZlibDecoder::new(bytes), cap, "zlib")
}

fn inflate_gzip_bounded(bytes: &[u8], cap: usize) -> Result<Vec<u8>, LoaderError> {
    inflate_reader_bounded(GzDecoder::new(bytes), cap, "gzip")
}

fn inflate_reader_bounded<R: Read>(
    decoder: R,
    cap: usize,
    label: &str,
) -> Result<Vec<u8>, LoaderError> {
    let mut out = Vec::new();
    let limit = (cap as u64).saturating_add(1);
    let mut limited = decoder.take(limit);
    let mut chunk = [0u8; 8192];
    loop {
        let n = limited
            .read(&mut chunk)
            .map_err(|err| LoaderError::Transform(format!("{label} inflate failed: {err}")))?;
        if n == 0 {
            break;
        }
        if out.len().saturating_add(n) > cap {
            return Err(LoaderError::Transform(format!(
                "{label} inflated output exceeds cap of {cap} bytes"
            )));
        }
        out.extend_from_slice(&chunk[..n]);
    }
    Ok(out)
}

/// Decode a UF2 firmware stream, returning `(lowest_target_addr, contiguous_payload)`.
///
/// Delegates validation and block parsing to [`crate::fw_containers::parse_uf2`]. Blocks flagged
/// `NOT_MAIN_FLASH` or `FILE_CONTAINER` are skipped, and gaps between non-adjacent regions are
/// zero-filled only if the total span stays within [`MAX_TRANSFORM_BYTES`].
pub fn decode_uf2(bytes: &[u8]) -> Result<(u32, Vec<u8>), LoaderError> {
    let img = parse_uf2(bytes)?;
    let Some(last) = img.regions.last() else {
        return Ok((0, Vec::new()));
    };
    let min_addr = img.base_addr;
    let min_u64 = u64::from(min_addr);
    let max_end = last
        .vaddr
        .checked_add(last.mem_len)
        .ok_or_else(|| terr("UF2 region end overflow"))?;
    let span = max_end.saturating_sub(min_u64);
    if span > MAX_TRANSFORM_BYTES as u64 {
        return Err(LoaderError::Transform(format!(
            "UF2 address span {span} exceeds limit {MAX_TRANSFORM_BYTES}"
        )));
    }
    let span_usize = usize::try_from(span)
        .map_err(|_err| LoaderError::Transform("UF2 span exceeds usize".to_string()))?;
    let mut out = vec![0u8; span_usize];
    for region in &img.regions {
        let dst_off = usize::try_from(region.vaddr.saturating_sub(min_u64))
            .map_err(|_err| terr("UF2 destination offset exceeds usize"))?;
        let src_off = usize::try_from(region.file_offset)
            .map_err(|_err| terr("UF2 source offset exceeds usize"))?;
        let len = usize::try_from(region.file_len)
            .map_err(|_err| terr("UF2 region length exceeds usize"))?;
        let src = img
            .data
            .get(src_off..src_off.saturating_add(len))
            .ok_or_else(|| terr("UF2 region slice out of bounds"))?;
        let dst = out
            .get_mut(dst_off..dst_off.saturating_add(len))
            .ok_or_else(|| terr("UF2 output slice out of bounds"))?;
        dst.copy_from_slice(src);
    }
    Ok((min_addr, out))
}

/// Validate a 64-byte legacy U-Boot `uImage` header (including header and payload CRC32) and
/// return the parsed header alongside its borrowed payload slice.
pub fn parse_uimage(bytes: &[u8]) -> Result<(UimageHeader, &[u8]), LoaderError> {
    if bytes.len() < UIMAGE_HEADER_LEN {
        return Err(LoaderError::Transform(
            "uImage truncated before 64-byte header".to_string(),
        ));
    }
    let magic = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    if magic != UIMAGE_MAGIC {
        return Err(LoaderError::Transform(format!(
            "invalid uImage magic {magic:#010x} (expected {UIMAGE_MAGIC:#010x})"
        )));
    }
    let stored_hcrc = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    let mut hdr_copy = [0u8; UIMAGE_HEADER_LEN];
    hdr_copy.copy_from_slice(&bytes[..UIMAGE_HEADER_LEN]);
    hdr_copy[4..8].fill(0);
    let actual_hcrc = crc32(&hdr_copy);
    if actual_hcrc != stored_hcrc {
        return Err(LoaderError::Transform(format!(
            "uImage header CRC32 mismatch: expected {stored_hcrc:#010x}, got {actual_hcrc:#010x}"
        )));
    }

    let data_size = u32::from_be_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    let load_addr = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let entry_point = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    let data_crc = u32::from_be_bytes([bytes[24], bytes[25], bytes[26], bytes[27]]);
    let os = bytes[28];
    let arch = bytes[29];
    let image_type = bytes[30];
    let compression = bytes[31];
    let name_raw = &bytes[32..64];
    let name_end = name_raw
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(name_raw.len());
    let name = String::from_utf8_lossy(&name_raw[..name_end]).into_owned();

    if data_size as usize > MAX_TRANSFORM_BYTES {
        return Err(terr("uImage data size exceeds MAX_TRANSFORM_BYTES"));
    }
    let end = UIMAGE_HEADER_LEN
        .checked_add(data_size as usize)
        .ok_or_else(|| terr("uImage end offset overflow"))?;
    let payload = bytes
        .get(UIMAGE_HEADER_LEN..end)
        .ok_or_else(|| terr("uImage payload truncated"))?;
    let actual_dcrc = crc32(payload);
    if actual_dcrc != data_crc {
        return Err(terr(format!(
            "uImage payload CRC32 mismatch: {actual_dcrc:#010x}"
        )));
    }

    Ok((
        UimageHeader {
            data_size,
            load_addr,
            entry_point,
            os,
            arch,
            image_type,
            compression,
            name,
            data_crc,
        },
        payload,
    ))
}

/// Parse an ESP-IDF firmware image header (24 bytes), verify its XOR checksum byte, and return
/// metadata plus the concatenated segment payload bytes.
pub fn parse_esp_idf(bytes: &[u8]) -> Result<(EspIdfInfo, Vec<u8>), LoaderError> {
    if bytes.len() < ESP_IDF_HEADER_LEN {
        return Err(LoaderError::Transform(
            "ESP-IDF image truncated before 24-byte header".to_string(),
        ));
    }
    if bytes[0] != ESP_IDF_MAGIC {
        return Err(LoaderError::Transform(format!(
            "invalid ESP-IDF magic {:#04x} (expected {ESP_IDF_MAGIC:#04x})",
            bytes[0]
        )));
    }
    let segment_count = bytes[1];
    let entry_addr = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    let chip_id = u16::from_le_bytes([bytes[12], bytes[13]]);
    let hash_appended = bytes[23] == 1;

    let mut pos = ESP_IDF_HEADER_LEN;
    let mut segments = Vec::with_capacity(usize::from(segment_count));
    let mut out = Vec::new();
    let mut checksum: u8 = 0xef;

    for seg_idx in 0..segment_count {
        let hdr_end = pos
            .checked_add(ESP_IDF_SEG_HEADER_LEN)
            .ok_or_else(|| LoaderError::Transform("ESP-IDF segment header overflow".to_string()))?;
        let sh = bytes.get(pos..hdr_end).ok_or_else(|| {
            LoaderError::Transform(format!(
                "ESP-IDF image truncated at segment {seg_idx} header"
            ))
        })?;
        pos = hdr_end;
        let load_addr = u32::from_le_bytes([sh[0], sh[1], sh[2], sh[3]]);
        let data_len = u32::from_le_bytes([sh[4], sh[5], sh[6], sh[7]]);
        let data_len_u = usize::try_from(data_len).map_err(|_err| {
            LoaderError::Transform("ESP-IDF segment length exceeds usize".to_string())
        })?;
        if out.len().saturating_add(data_len_u) > MAX_TRANSFORM_BYTES {
            return Err(LoaderError::Transform(format!(
                "ESP-IDF segments exceed limit {MAX_TRANSFORM_BYTES}"
            )));
        }
        let data_end = pos
            .checked_add(data_len_u)
            .ok_or_else(|| LoaderError::Transform("ESP-IDF segment data overflow".to_string()))?;
        let data = bytes.get(pos..data_end).ok_or_else(|| {
            LoaderError::Transform(format!(
                "ESP-IDF image truncated in segment {seg_idx} payload (need {data_len} bytes)"
            ))
        })?;
        pos = data_end;
        for &b in data {
            checksum ^= b;
        }
        segments.push((load_addr, data_len));
        out.extend_from_slice(data);
    }

    // Pad up to the next 16-byte boundary minus 1; the 16th byte holds the XOR checksum.
    let pad = (16 - (pos % 16)) - 1;
    let cksum_pos = pos
        .checked_add(pad)
        .ok_or_else(|| LoaderError::Transform("ESP-IDF checksum offset overflow".to_string()))?;
    let stored = *bytes
        .get(cksum_pos)
        .ok_or_else(|| terr("ESP-IDF truncated before XOR checksum byte"))?;
    if stored != checksum {
        return Err(terr(format!(
            "ESP-IDF XOR checksum mismatch: {stored:#04x}"
        )));
    }
    if hash_appended {
        let sha_start = cksum_pos + 1;
        let sha_end = sha_start
            .checked_add(32)
            .ok_or_else(|| LoaderError::Transform("ESP-IDF SHA-256 offset overflow".to_string()))?;
        let stored_sha = bytes
            .get(sha_start..sha_end)
            .ok_or_else(|| terr("ESP-IDF truncated before 32-byte SHA-256 digest"))?;
        let actual_sha: [u8; 32] = Sha256::digest(&bytes[..sha_start]).into();
        if stored_sha != actual_sha {
            return Err(terr("ESP-IDF appended SHA-256 digest mismatch"));
        }
    }

    Ok((
        EspIdfInfo {
            segment_count,
            entry_addr,
            chip_id,
            hash_appended,
            segments,
        },
        out,
    ))
}

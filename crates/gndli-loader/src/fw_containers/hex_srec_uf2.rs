// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room Intel HEX (record types `00..=05`), Motorola S-Record (`S0..S9`), and UF2
//! (512-byte blocks with family ID metadata) firmware image parsers.
//!
//! Strictly bounds-checked, deterministic (`BTreeMap`/`BTreeSet`), `#![forbid(unsafe_code)]`,
//! and `wasm32-unknown-unknown`-clean.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{ArchId, DEFAULT_RAM_SPACE, Endianness, Perms};
use serde::{Deserialize, Serialize};

use crate::detect::custom_arch_id_from_language;
use crate::error::LoaderError;
use crate::fw_containers::{MAX_FW_CONTAINER_BYTES, fw_err, read_u32_le};
use crate::recipe::LoadRegion;

/// Fixed byte length of every UF2 block.
pub const UF2_BLOCK_SIZE: usize = 512;

/// First 32-bit little-endian UF2 block header magic (`"UF2\n"`).
pub const UF2_MAGIC_START0: u32 = 0x0a32_4655;

/// Second 32-bit little-endian UF2 block header magic.
pub const UF2_MAGIC_START1: u32 = 0x9e5d_5157;

/// Final 32-bit little-endian UF2 block footer magic (bytes `508..512`).
pub const UF2_MAGIC_END: u32 = 0x0ab1_6f30;

/// UF2 flag indicating a block should not be written to main flash.
pub const UF2_FLAG_NOT_MAIN_FLASH: u32 = 0x0000_0001;

/// UF2 flag indicating a file-container block rather than raw flash data.
pub const UF2_FLAG_FILE_CONTAINER: u32 = 0x0000_1000;

/// UF2 flag indicating bytes `28..32` carry a target family identifier instead of `fileSize`.
pub const UF2_FLAG_FAMILY_ID_PRESENT: u32 = 0x0000_2000;

/// UF2 flag indicating an MD5 checksum is appended to the payload.
pub const UF2_FLAG_MD5_PRESENT: u32 = 0x0000_4000;

/// UF2 flag indicating extension tags follow the payload bytes.
pub const UF2_FLAG_EXTENSION_TAGS: u32 = 0x0000_8000;

/// Maximum payload bytes carried inside a single 512-byte UF2 block.
pub const UF2_MAX_PAYLOAD: usize = 476;

/// Maximum number of UF2 blocks accepted (`256 MiB / 512`).
pub const MAX_UF2_BLOCKS: usize = MAX_FW_CONTAINER_BYTES / UF2_BLOCK_SIZE;

/// Maximum text input length scanned for Intel HEX or S-Record lines (256 MiB).
const MAX_HEX_TEXT_BYTES: usize = MAX_FW_CONTAINER_BYTES;

/// Maximum hex digits after `:` in a valid Intel HEX record (`(255 + 5) * 2 = 520`).
const MAX_IHEX_RECORD_HEX_LEN: usize = (u8::MAX as usize + 5) * 2;

/// Maximum hex digits after `S<type>` in a valid Motorola S-Record (`(255 + 1) * 2 = 512`).
const MAX_SREC_RECORD_HEX_LEN: usize = (u8::MAX as usize + 1) * 2;

/// Maximum prefix lines inspected by the fast format sniffers.
const SNIFF_MAX_LINE_BYTES: usize = 1024;

/// Parsed Intel HEX image with strict record-length validation across types `00..=05`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntelHexImage {
    /// Coalesced virtual load regions pointing into [`Self::data`].
    pub regions: Vec<LoadRegion>,
    /// Concatenated decoded payload bytes referenced by `regions`.
    pub data: Vec<u8>,
    /// Optional start/entry address from `03` (CS:IP) or `05` (SLA) records.
    pub start_addr: Option<u64>,
    /// Sorted set of Intel HEX record types (`0x00..=0x05`) encountered before EOF.
    pub record_types: BTreeSet<u8>,
    /// Total number of non-empty Intel HEX records parsed (including EOF).
    pub record_count: usize,
}

/// Parsed Motorola S-Record image (`S0..S9`) with optional `S0` header text and start address.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SrecImage {
    /// Coalesced virtual load regions pointing into [`Self::data`].
    pub regions: Vec<LoadRegion>,
    /// Concatenated decoded payload bytes referenced by `regions`.
    pub data: Vec<u8>,
    /// Optional start/entry address from `S7`/`S8`/`S9` records.
    pub start_addr: Option<u64>,
    /// Optional decoded `S0` module header string (UTF-8 lossy, NUL-trimmed).
    pub header: Option<String>,
    /// Sorted set of S-Record type digits (`b'0'..=b'9'`) encountered.
    pub record_types: BTreeSet<u8>,
    /// Total number of non-empty S-Record lines parsed.
    pub record_count: usize,
}

/// Header metadata parsed from a single validated 512-byte UF2 block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Uf2BlockInfo {
    /// Block flag bitmask.
    pub flags: u32,
    /// Target flash/RAM address in bytes.
    pub target_addr: u32,
    /// Number of valid payload bytes (`0..=476`).
    pub payload_size: u32,
    /// Sequential 0-based block index declared in the block header.
    pub block_no: u32,
    /// Total number of blocks declared in the stream (`0` if omitted by producer).
    pub num_blocks: u32,
    /// Target family identifier when [`UF2_FLAG_FAMILY_ID_PRESENT`] is set.
    pub family_id: Option<u32>,
    /// File size field when [`UF2_FLAG_FAMILY_ID_PRESENT`] is clear.
    pub file_size: Option<u32>,
    /// `true` if flagged `NOT_MAIN_FLASH` or `FILE_CONTAINER` (excluded from flash regions).
    pub skipped: bool,
}

/// Architecture metadata resolved from a public UF2 family identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Uf2FamilyInfo {
    /// Public 32-bit UF2 family identifier.
    pub family_id: u32,
    /// Short generic architecture/MCU family label.
    pub label: &'static str,
    /// Default target architecture.
    pub arch: ArchId,
    /// Default target byte order.
    pub endian: Endianness,
}

/// Decoded UF2 firmware image preserving per-block metadata, family IDs, and sparse regions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Uf2Image {
    /// Validated per-block headers in stream order.
    pub blocks: Vec<Uf2BlockInfo>,
    /// Coalesced, non-overlapping flash load regions pointing into [`Self::data`].
    pub regions: Vec<LoadRegion>,
    /// Concatenated payload bytes of all non-skipped flash blocks in ascending address order.
    pub data: Vec<u8>,
    /// Sorted unique family identifiers encountered across all blocks.
    pub family_ids: BTreeSet<u32>,
    /// Total number of 512-byte blocks in the input stream.
    pub total_blocks: usize,
    /// Number of blocks skipped due to `NOT_MAIN_FLASH` or `FILE_CONTAINER`.
    pub skipped_blocks: usize,
    /// Lowest mapped target address (`0` when all blocks were skipped or empty).
    pub base_addr: u32,
}

struct HexChunk {
    vaddr: u64,
    payload: Vec<u8>,
}

struct CoalescedHex {
    regions: Vec<LoadRegion>,
    data: Vec<u8>,
}

/// Parse and strictly validate an Intel HEX document (record types `00..=05`).
pub fn parse_intel_hex(bytes: &[u8]) -> Result<IntelHexImage, LoaderError> {
    const KIND: &str = "Intel HEX";
    if bytes.is_empty() {
        return Err(LoaderError::HexRecord {
            kind: KIND,
            line: 1,
            reason: "empty Intel HEX input".to_string(),
        });
    }
    if bytes.len() > MAX_HEX_TEXT_BYTES {
        return Err(fw_err(format!(
            "Intel HEX input {} bytes exceeds limit {MAX_HEX_TEXT_BYTES}",
            bytes.len()
        )));
    }
    let text = strip_utf8_bom(bytes, KIND)?;
    let mut upper_base = 0u64;
    let mut chunks: Vec<HexChunk> = Vec::new();
    let mut record_types = BTreeSet::new();
    let mut record_count = 0usize;
    let mut saw_eof = false;
    let mut start_addr = None;

    for (idx, raw_line) in text.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let Some(hex) = line.strip_prefix(':') else {
            return Err(LoaderError::HexRecord {
                kind: KIND,
                line: line_no,
                reason: "record does not start with ':'".to_string(),
            });
        };
        if hex.len() > MAX_IHEX_RECORD_HEX_LEN {
            return Err(LoaderError::HexRecord {
                kind: KIND,
                line: line_no,
                reason: format!(
                    "record length {} hex digits exceeds maximum {MAX_IHEX_RECORD_HEX_LEN}",
                    hex.len()
                ),
            });
        }
        let rec = decode_hex_bytes(hex, KIND, line_no)?;
        if rec.len() < 5 {
            return Err(LoaderError::HexRecord {
                kind: KIND,
                line: line_no,
                reason: "record shorter than minimum 5 bytes".to_string(),
            });
        }
        let count = usize::from(rec[0]);
        if rec.len() != count + 5 {
            return Err(LoaderError::HexRecord {
                kind: KIND,
                line: line_no,
                reason: format!(
                    "byte count {count} disagrees with record length {}",
                    rec.len()
                ),
            });
        }
        let sum = rec.iter().fold(0u8, |acc, &b| acc.wrapping_add(b));
        if sum != 0 {
            return Err(LoaderError::HexRecord {
                kind: KIND,
                line: line_no,
                reason: format!("checksum mismatch (residual {sum:#04x})"),
            });
        }
        let addr16 = u64::from(u16::from_be_bytes([rec[1], rec[2]]));
        let rec_type = rec[3];
        let payload = &rec[4..4 + count];

        match rec_type {
            0x00 => {
                if count > 0 {
                    let vaddr =
                        upper_base
                            .checked_add(addr16)
                            .ok_or_else(|| LoaderError::HexRecord {
                                kind: KIND,
                                line: line_no,
                                reason: "address overflow".to_string(),
                            })?;
                    chunks.push(HexChunk {
                        vaddr,
                        payload: payload.to_vec(),
                    });
                }
            }
            0x01 => {
                if count != 0 {
                    return Err(LoaderError::HexRecord {
                        kind: KIND,
                        line: line_no,
                        reason: format!("EOF record (01) must have byte count 0, got {count}"),
                    });
                }
                let _inserted = record_types.insert(rec_type);
                record_count += 1;
                saw_eof = true;
                break;
            }
            0x02 => {
                if count != 2 {
                    return Err(LoaderError::HexRecord {
                        kind: KIND,
                        line: line_no,
                        reason: format!("record 02 requires byte count 2, got {count}"),
                    });
                }
                let seg = u64::from(u16::from_be_bytes([payload[0], payload[1]]));
                upper_base = seg << 4;
            }
            0x04 => {
                if count != 2 {
                    return Err(LoaderError::HexRecord {
                        kind: KIND,
                        line: line_no,
                        reason: format!("record 04 requires byte count 2, got {count}"),
                    });
                }
                let hi = u64::from(u16::from_be_bytes([payload[0], payload[1]]));
                upper_base = hi << 16;
            }
            0x03 => {
                if count != 4 {
                    return Err(LoaderError::HexRecord {
                        kind: KIND,
                        line: line_no,
                        reason: format!(
                            "start-address record 03 requires byte count 4, got {count}"
                        ),
                    });
                }
                let cs = u64::from(u16::from_be_bytes([payload[0], payload[1]]));
                let ip = u64::from(u16::from_be_bytes([payload[2], payload[3]]));
                start_addr = Some((cs << 4) + ip);
            }
            0x05 => {
                if count != 4 {
                    return Err(LoaderError::HexRecord {
                        kind: KIND,
                        line: line_no,
                        reason: format!(
                            "start-address record 05 requires byte count 4, got {count}"
                        ),
                    });
                }
                start_addr = Some(u64::from(u32::from_be_bytes([
                    payload[0], payload[1], payload[2], payload[3],
                ])));
            }
            other => {
                return Err(LoaderError::HexRecord {
                    kind: KIND,
                    line: line_no,
                    reason: format!("unsupported record type {other:#04x}"),
                });
            }
        }
        let _inserted = record_types.insert(rec_type);
        record_count += 1;
    }

    if !saw_eof {
        return Err(LoaderError::HexRecord {
            kind: KIND,
            line: text.lines().count().max(1),
            reason: "missing EOF record (type 01)".to_string(),
        });
    }

    let coalesced = coalesce_hex_chunks("ihex", chunks)?;
    Ok(IntelHexImage {
        regions: coalesced.regions,
        data: coalesced.data,
        start_addr,
        record_types,
        record_count,
    })
}

/// Parse and strictly validate a Motorola S-Record document (`S0..S9`, excluding reserved `S4`).
pub fn parse_motorola_srec(bytes: &[u8]) -> Result<SrecImage, LoaderError> {
    const KIND: &str = "S-Record";
    if bytes.is_empty() {
        return Err(LoaderError::HexRecord {
            kind: KIND,
            line: 1,
            reason: "empty S-Record input".to_string(),
        });
    }
    if bytes.len() > MAX_HEX_TEXT_BYTES {
        return Err(fw_err(format!(
            "S-Record input {} bytes exceeds limit {MAX_HEX_TEXT_BYTES}",
            bytes.len()
        )));
    }
    let text = strip_utf8_bom(bytes, KIND)?;
    let mut chunks: Vec<HexChunk> = Vec::new();
    let mut start_addr = None;
    let mut record_types = BTreeSet::new();
    let mut record_count = 0usize;
    let mut data_record_count = 0u64;
    let mut header = None;

    for (idx, raw_line) in text.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let Some(rest) = line.strip_prefix('S') else {
            return Err(LoaderError::HexRecord {
                kind: KIND,
                line: line_no,
                reason: "record does not start with 'S'".to_string(),
            });
        };
        let mut chars = rest.chars();
        let Some(rec_char) = chars.next() else {
            return Err(LoaderError::HexRecord {
                kind: KIND,
                line: line_no,
                reason: "missing record type digit".to_string(),
            });
        };
        let hex = chars.as_str();
        if hex.len() > MAX_SREC_RECORD_HEX_LEN {
            return Err(LoaderError::HexRecord {
                kind: KIND,
                line: line_no,
                reason: format!(
                    "record length {} hex digits exceeds maximum {MAX_SREC_RECORD_HEX_LEN}",
                    hex.len()
                ),
            });
        }
        let rec = decode_hex_bytes(hex, KIND, line_no)?;
        if rec.len() < 2 {
            return Err(LoaderError::HexRecord {
                kind: KIND,
                line: line_no,
                reason: "record truncated before count/checksum".to_string(),
            });
        }
        let count = usize::from(rec[0]);
        if rec.len() != count + 1 {
            return Err(LoaderError::HexRecord {
                kind: KIND,
                line: line_no,
                reason: format!(
                    "byte count {count} disagrees with record length {}",
                    rec.len()
                ),
            });
        }
        let sum = rec[..rec.len() - 1]
            .iter()
            .fold(0u8, |acc, &b| acc.wrapping_add(b));
        let expected_cs = !sum;
        let actual_cs = rec[rec.len() - 1];
        if expected_cs != actual_cs {
            return Err(LoaderError::HexRecord {
                kind: KIND,
                line: line_no,
                reason: format!(
                    "checksum mismatch: got {actual_cs:#04x}, expected {expected_cs:#04x}"
                ),
            });
        }
        let body = &rec[1..rec.len() - 1];
        match rec_char {
            '0' => {
                if body.len() < 2 {
                    return Err(LoaderError::HexRecord {
                        kind: KIND,
                        line: line_no,
                        reason: "S0 record shorter than 2-byte address".to_string(),
                    });
                }
                if header.is_none() && body.len() > 2 {
                    let hdr_bytes = &body[2..];
                    let end = hdr_bytes
                        .iter()
                        .position(|&b| b == 0)
                        .unwrap_or(hdr_bytes.len());
                    header = Some(String::from_utf8_lossy(&hdr_bytes[..end]).into_owned());
                }
            }
            '1'..='3' => {
                let addr_len = match rec_char {
                    '1' => 2,
                    '2' => 3,
                    _ => 4,
                };
                if body.len() < addr_len {
                    return Err(LoaderError::HexRecord {
                        kind: KIND,
                        line: line_no,
                        reason: format!("S{rec_char} record shorter than {addr_len}-byte address"),
                    });
                }
                let addr = read_be_addr(&body[..addr_len]);
                data_record_count = data_record_count.saturating_add(1);
                if body.len() > addr_len {
                    chunks.push(HexChunk {
                        vaddr: addr,
                        payload: body[addr_len..].to_vec(),
                    });
                }
            }
            '5' => {
                if body.len() != 2 {
                    return Err(LoaderError::HexRecord {
                        kind: KIND,
                        line: line_no,
                        reason: format!(
                            "S5 count record must carry 2-byte count, got {}",
                            body.len()
                        ),
                    });
                }
                let expected = u64::from(u16::from_be_bytes([body[0], body[1]]));
                if expected != data_record_count {
                    return Err(LoaderError::HexRecord {
                        kind: KIND,
                        line: line_no,
                        reason: format!(
                            "S5 data-record count mismatch: declared {expected}, observed {data_record_count}"
                        ),
                    });
                }
            }
            '6' => {
                if body.len() != 3 {
                    return Err(LoaderError::HexRecord {
                        kind: KIND,
                        line: line_no,
                        reason: format!(
                            "S6 count record must carry 3-byte count, got {}",
                            body.len()
                        ),
                    });
                }
                let expected = u64::from(u32::from_be_bytes([0, body[0], body[1], body[2]]));
                if expected != data_record_count {
                    return Err(LoaderError::HexRecord {
                        kind: KIND,
                        line: line_no,
                        reason: format!(
                            "S6 data-record count mismatch: declared {expected}, observed {data_record_count}"
                        ),
                    });
                }
            }
            '7'..='9' => {
                let want = match rec_char {
                    '7' => 4,
                    '8' => 3,
                    _ => 2,
                };
                if body.len() != want {
                    return Err(LoaderError::HexRecord {
                        kind: KIND,
                        line: line_no,
                        reason: format!(
                            "S{rec_char} termination record requires {want}-byte address, got {}",
                            body.len()
                        ),
                    });
                }
                start_addr = Some(read_be_addr(body));
            }
            other => {
                return Err(LoaderError::HexRecord {
                    kind: KIND,
                    line: line_no,
                    reason: format!("unsupported S-Record type S{other}"),
                });
            }
        }
        let _inserted = record_types.insert(rec_char as u8);
        record_count += 1;
    }

    if record_count == 0 {
        return Err(LoaderError::HexRecord {
            kind: KIND,
            line: 1,
            reason: "no S-Record lines found".to_string(),
        });
    }

    let coalesced = coalesce_hex_chunks("srec", chunks)?;
    Ok(SrecImage {
        regions: coalesced.regions,
        data: coalesced.data,
        start_addr,
        header,
        record_types,
        record_count,
    })
}

/// Parse a UF2 firmware stream (512-byte blocks), validating all magic markers, payload lengths,
/// block indices, family IDs, and non-overlapping target addresses.
pub fn parse_uf2(bytes: &[u8]) -> Result<Uf2Image, LoaderError> {
    if bytes.is_empty() || !bytes.len().is_multiple_of(UF2_BLOCK_SIZE) {
        return Err(fw_err(format!(
            "UF2 length {} is not a non-zero multiple of {UF2_BLOCK_SIZE}",
            bytes.len()
        )));
    }
    let total_blocks = bytes.len() / UF2_BLOCK_SIZE;
    if total_blocks > MAX_UF2_BLOCKS {
        return Err(fw_err(format!(
            "UF2 block count {total_blocks} exceeds limit {MAX_UF2_BLOCKS}"
        )));
    }

    let mut blocks = Vec::with_capacity(total_blocks.min(4096));
    let mut family_ids = BTreeSet::new();
    let mut active: BTreeMap<u32, &[u8]> = BTreeMap::new();
    let mut skipped_blocks = 0usize;
    let skip_mask = UF2_FLAG_NOT_MAIN_FLASH | UF2_FLAG_FILE_CONTAINER;

    for idx in 0..total_blocks {
        let base = idx * UF2_BLOCK_SIZE;
        let blk = &bytes[base..base + UF2_BLOCK_SIZE];
        let m0 = read_u32_le(blk, 0)?;
        let m1 = read_u32_le(blk, 4)?;
        let mend = read_u32_le(blk, 508)?;
        if m0 != UF2_MAGIC_START0 || m1 != UF2_MAGIC_START1 || mend != UF2_MAGIC_END {
            return Err(fw_err(format!("UF2 block {idx} has invalid magic bytes")));
        }
        let flags = read_u32_le(blk, 8)?;
        let target_addr = read_u32_le(blk, 12)?;
        let payload_size = read_u32_le(blk, 16)?;
        let block_no = read_u32_le(blk, 20)?;
        let num_blocks = read_u32_le(blk, 24)?;
        let extra = read_u32_le(blk, 28)?;

        if payload_size as usize > UF2_MAX_PAYLOAD {
            return Err(fw_err(format!(
                "UF2 block {idx} payload_size {payload_size} exceeds {UF2_MAX_PAYLOAD}"
            )));
        }
        if num_blocks > 0 && block_no >= num_blocks {
            return Err(fw_err(format!(
                "UF2 block {idx} block_no {block_no} >= num_blocks {num_blocks}"
            )));
        }
        let (family_id, file_size) = if (flags & UF2_FLAG_FAMILY_ID_PRESENT) != 0 {
            let _inserted = family_ids.insert(extra);
            (Some(extra), None)
        } else {
            (None, Some(extra))
        };
        let skipped = (flags & skip_mask) != 0;
        blocks.push(Uf2BlockInfo {
            flags,
            target_addr,
            payload_size,
            block_no,
            num_blocks,
            family_id,
            file_size,
            skipped,
        });
        if skipped {
            skipped_blocks += 1;
            continue;
        }
        let payload = &blk[32..32 + payload_size as usize];
        if !payload.is_empty() && active.insert(target_addr, payload).is_some() {
            return Err(fw_err(format!(
                "UF2 duplicate target address {target_addr:#010x}"
            )));
        }
    }

    let mut regions: Vec<LoadRegion> = Vec::new();
    let mut data: Vec<u8> = Vec::new();
    let base_addr = active.keys().next().copied().unwrap_or(0);

    for (addr32, payload) in active {
        let vaddr = u64::from(addr32);
        let plen = payload.len() as u64;
        let next_total =
            data.len()
                .checked_add(payload.len())
                .ok_or_else(|| LoaderError::AddressOverflow {
                    context: "accumulating UF2 payload size".to_string(),
                })?;
        if next_total > MAX_FW_CONTAINER_BYTES {
            return Err(fw_err(format!(
                "UF2 decoded payload exceeds limit {MAX_FW_CONTAINER_BYTES}"
            )));
        }
        if let Some(last) = regions.last_mut() {
            let last_end = last.vaddr.checked_add(last.mem_len).ok_or_else(|| {
                LoaderError::AddressOverflow {
                    context: "coalescing UF2 regions".to_string(),
                }
            })?;
            if vaddr < last_end {
                return Err(fw_err(format!(
                    "UF2 overlapping blocks at {vaddr:#x} (previous ended at {last_end:#x})"
                )));
            }
            if vaddr == last_end {
                data.extend_from_slice(payload);
                last.file_len += plen;
                last.mem_len += plen;
                continue;
            }
        }
        let file_offset = data.len() as u64;
        data.extend_from_slice(payload);
        let region_idx = regions.len();
        regions.push(LoadRegion {
            name: format!("uf2_{region_idx}"),
            file_offset,
            file_len: plen,
            vaddr,
            mem_len: plen,
            perms: Perms::RWX,
            zero_fill: false,
            space: DEFAULT_RAM_SPACE,
        });
    }

    Ok(Uf2Image {
        blocks,
        regions,
        data,
        family_ids,
        total_blocks,
        skipped_blocks,
        base_addr,
    })
}

/// Resolve a public UF2 family identifier to its default target architecture and label.
#[must_use]
pub fn uf2_family_arch_hint(family_id: u32) -> Option<Uf2FamilyInfo> {
    let thumb = |label| {
        Some(Uf2FamilyInfo {
            family_id,
            label,
            arch: ArchId::Thumb,
            endian: Endianness::Little,
        })
    };
    let rv32 = |label| {
        Some(Uf2FamilyInfo {
            family_id,
            label,
            arch: ArchId::Riscv32,
            endian: Endianness::Little,
        })
    };
    let xtensa = |label| {
        Some(Uf2FamilyInfo {
            family_id,
            label,
            arch: custom_arch_id_from_language("Xtensa:LE:32:default"),
            endian: Endianness::Little,
        })
    };
    match family_id {
        0xe48b_ff56 => thumb("RP2040"),
        0xe48b_ff59 => thumb("RP2350-ARM"),
        0xe48b_ff5b => thumb("RP2350-ARM-NS"),
        0xe48b_ff5a => rv32("RP2350-RISCV"),
        0x68ed_2b88 => thumb("SAMD21"),
        0x5511_4460 => thumb("SAMD51"),
        0xada5_2840 => thumb("nRF52840"),
        0x1b57_745f => thumb("nRF52"),
        0x621e_937a => thumb("nRF52833"),
        0x5775_5a57 => thumb("STM32F4"),
        0x6db6_6082 => thumb("STM32H7"),
        0x00ff_6919 => thumb("STM32L4"),
        0x5ee2_1072 => thumb("STM32F1"),
        0xbfdd_4eee => xtensa("ESP32-S2"),
        0xc47e_5767 => xtensa("ESP32-S3"),
        0xd42b_a06c => rv32("ESP32-C3"),
        0x2b88_d29c => rv32("ESP32-C2"),
        0x3327_26f6 => rv32("ESP32-H2"),
        0x540d_df62 => rv32("ESP32-C6"),
        0x4fb2_d5bd => thumb("i.MX-RT10xx"),
        _ => None,
    }
}

/// Fast non-allocating check whether `bytes` starts with valid UF2 block magic and framing.
#[must_use]
pub fn looks_like_uf2(bytes: &[u8]) -> bool {
    if bytes.len() < UF2_BLOCK_SIZE || !bytes.len().is_multiple_of(UF2_BLOCK_SIZE) {
        return false;
    }
    let m0 = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let m1 = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    let mend = u32::from_le_bytes([bytes[508], bytes[509], bytes[510], bytes[511]]);
    m0 == UF2_MAGIC_START0 && m1 == UF2_MAGIC_START1 && mend == UF2_MAGIC_END
}

/// Fast check verifying the first non-empty line is a checksum-valid Intel HEX record.
#[must_use]
pub fn looks_like_ihex(bytes: &[u8]) -> bool {
    let Some(line) = first_trimmed_ascii_line(bytes) else {
        return false;
    };
    let Some(hex) = line.strip_prefix(b":") else {
        return false;
    };
    if hex.len() < 10 || !hex.len().is_multiple_of(2) {
        return false;
    }
    let Some(count) = parse_hex_byte(hex, 0) else {
        return false;
    };
    if hex.len() != (usize::from(count) + 5) * 2 {
        return false;
    }
    let Some(rec_type) = parse_hex_byte(hex, 6) else {
        return false;
    };
    if rec_type > 0x05 {
        return false;
    }
    let mut sum = 0u8;
    let mut off = 0usize;
    while off < hex.len() {
        let Some(b) = parse_hex_byte(hex, off) else {
            return false;
        };
        sum = sum.wrapping_add(b);
        off += 2;
    }
    sum == 0
}

/// Fast check verifying the first non-empty line is a checksum-valid Motorola S-Record.
#[must_use]
pub fn looks_like_srec(bytes: &[u8]) -> bool {
    let Some(line) = first_trimmed_ascii_line(bytes) else {
        return false;
    };
    if line.len() < 6 || line[0] != b'S' {
        return false;
    }
    if !matches!(line[1], b'0'..=b'3' | b'5'..=b'9') {
        return false;
    }
    let hex = &line[2..];
    if !hex.len().is_multiple_of(2) {
        return false;
    }
    let Some(count) = parse_hex_byte(hex, 0) else {
        return false;
    };
    if hex.len() != (usize::from(count) + 1) * 2 || count < 3 {
        return false;
    }
    let mut sum = 0u8;
    let mut off = 0usize;
    while off + 2 < hex.len() {
        let Some(b) = parse_hex_byte(hex, off) else {
            return false;
        };
        sum = sum.wrapping_add(b);
        off += 2;
    }
    let Some(actual) = parse_hex_byte(hex, hex.len() - 2) else {
        return false;
    };
    !sum == actual
}

fn strip_utf8_bom<'a>(bytes: &'a [u8], kind: &'static str) -> Result<&'a str, LoaderError> {
    let stripped = bytes.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(bytes);
    std::str::from_utf8(stripped).map_err(|err| LoaderError::HexRecord {
        kind,
        line: 1,
        reason: format!("input is not valid UTF-8: {err}"),
    })
}

fn first_trimmed_ascii_line(bytes: &[u8]) -> Option<&[u8]> {
    let mut s = bytes.strip_prefix(&[0xef, 0xbb, 0xbf]).unwrap_or(bytes);
    while let Some((&b, rest)) = s.split_first() {
        if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
            s = rest;
        } else {
            break;
        }
    }
    if s.is_empty() {
        return None;
    }
    let cap = s.len().min(SNIFF_MAX_LINE_BYTES);
    let slice = &s[..cap];
    let mut end = slice
        .iter()
        .position(|&b| b == b'\n')
        .unwrap_or(slice.len());
    while end > 0 && matches!(slice[end - 1], b' ' | b'\t' | b'\r') {
        end -= 1;
    }
    (end > 0).then_some(&slice[..end])
}

const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn parse_hex_byte(raw: &[u8], off: usize) -> Option<u8> {
    let hi = hex_nibble(*raw.get(off)?)?;
    let lo = hex_nibble(*raw.get(off.checked_add(1)?)?)?;
    Some((hi << 4) | lo)
}

fn read_be_addr(bytes: &[u8]) -> u64 {
    let mut addr = 0u64;
    for &b in bytes {
        addr = (addr << 8) | u64::from(b);
    }
    addr
}

fn decode_hex_bytes(hex: &str, kind: &'static str, line: usize) -> Result<Vec<u8>, LoaderError> {
    if !hex.len().is_multiple_of(2) {
        return Err(LoaderError::HexRecord {
            kind,
            line,
            reason: "odd number of hex digits".to_string(),
        });
    }
    let mut out = Vec::with_capacity(hex.len() / 2);
    let raw = hex.as_bytes();
    for pair in raw.as_chunks::<2>().0 {
        let hi = hex_nibble(pair[0]).ok_or_else(|| LoaderError::HexRecord {
            kind,
            line,
            reason: "non-hex character in record".to_string(),
        })?;
        let lo = hex_nibble(pair[1]).ok_or_else(|| LoaderError::HexRecord {
            kind,
            line,
            reason: "non-hex character in record".to_string(),
        })?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn coalesce_hex_chunks(
    prefix: &'static str,
    mut chunks: Vec<HexChunk>,
) -> Result<CoalescedHex, LoaderError> {
    chunks.sort_by_key(|c| c.vaddr);
    let mut regions: Vec<LoadRegion> = Vec::new();
    let mut data: Vec<u8> = Vec::new();

    for chunk in chunks {
        let vaddr = chunk.vaddr;
        let plen = chunk.payload.len() as u64;
        if let Some(last) = regions.last_mut() {
            let last_end = last.vaddr.checked_add(last.mem_len).ok_or_else(|| {
                LoaderError::AddressOverflow {
                    context: "coalescing hex record regions".to_string(),
                }
            })?;
            if vaddr < last_end {
                return Err(LoaderError::HexRecord {
                    kind: prefix,
                    line: 0,
                    reason: format!("overlapping record at {vaddr:#x}"),
                });
            }
            if vaddr == last_end {
                data.extend_from_slice(&chunk.payload);
                last.file_len += plen;
                last.mem_len += plen;
                continue;
            }
        }
        let file_offset = data.len() as u64;
        data.extend_from_slice(&chunk.payload);
        let idx = regions.len();
        regions.push(LoadRegion {
            name: format!("{prefix}_{idx}"),
            file_offset,
            file_len: plen,
            vaddr,
            mem_len: plen,
            perms: Perms::RWX,
            zero_fill: false,
            space: DEFAULT_RAM_SPACE,
        });
    }

    Ok(CoalescedHex { regions, data })
}

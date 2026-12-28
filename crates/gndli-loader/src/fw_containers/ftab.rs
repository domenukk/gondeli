// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room `FTAB` table-of-contents firmware container parser (`rkosftab` magic at offset `0x20`).
//!
//! ## Binary layout (little-endian)
//!
//! - `0x00..0x04`: `generation` (`u32`)
//! - `0x04..0x08`: `valid` (`u32`)
//! - `0x08..0x0c`: `aux_offset` (`u32`, optional metadata/ticket offset)
//! - `0x0c..0x10`: `aux_len` (`u32`, optional metadata/ticket length)
//! - `0x10..0x20`: `reserved_words` (`[u32; 4]`)
//! - `0x20..0x28`: `magic` (`b"rkosftab"`)
//! - `0x28..0x2c`: `entry_count` (`u32`, `0..=MAX_FTAB_ENTRIES`)
//! - `0x2c..0x30`: `header_reserved` (`u32`)
//! - `0x30..0x30 + entry_count * 16`: array of 16-byte entries:
//!   - `0..4`: `tag` (`[u8; 4]`)
//!   - `4..8`: `offset` (`u32`, byte offset from start of container)
//!   - `8..12`: `len` (`u32`, byte length of entry payload)
//!   - `12..16`: `reserved` (`u32`)

use std::collections::BTreeMap;

use gndli_core::{DEFAULT_RAM_SPACE, Perms};
use serde::{Deserialize, Serialize};

use crate::error::LoaderError;
use crate::fw_containers::{fw_err, read_u32_le};
use crate::recipe::LoadRegion;

/// 8-byte ASCII magic stored at offset [`FTAB_MAGIC_OFFSET`] (`0x20`).
pub const FTAB_MAGIC: &[u8; 8] = b"rkosftab";

/// Byte offset of [`FTAB_MAGIC`] inside an `FTAB` header.
pub const FTAB_MAGIC_OFFSET: usize = 0x20;

/// Fixed byte length of the `FTAB` header (`0x30` = 48 bytes).
pub const FTAB_HEADER_LEN: usize = 48;

/// Fixed byte length of each `FTAB` table-of-contents entry (16 bytes).
pub const FTAB_ENTRY_SIZE: usize = 16;

/// Maximum number of `FTAB` entries accepted in a single container.
pub const MAX_FTAB_ENTRIES: usize = 4096;

/// Single validated 16-byte entry inside an `FTAB` table of contents.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FtabEntry {
    /// Raw 4-byte entry tag.
    pub tag: [u8; 4],
    /// Lossy printable representation of `tag` (trailing NULs trimmed).
    pub tag_str: String,
    /// Byte offset of the entry payload from the start of the `FTAB` buffer.
    pub offset: u32,
    /// Byte length of the entry payload.
    pub len: u32,
    /// Reserved 32-bit field.
    pub reserved: u32,
}

/// Parsed `FTAB` header and validated entry table.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FtabImage {
    /// Header generation counter (`0x00`).
    pub generation: u32,
    /// Header validity word (`0x04`).
    pub valid: u32,
    /// Optional auxiliary metadata/ticket offset (`0x08`).
    pub aux_offset: u32,
    /// Optional auxiliary metadata/ticket length (`0x0c`).
    pub aux_len: u32,
    /// Reserved 32-bit header words at `0x10..0x20`.
    pub reserved_words: [u32; 4],
    /// Reserved 32-bit header word at `0x2c..0x30`.
    pub header_reserved: u32,
    /// Validated entries in table order.
    pub entries: Vec<FtabEntry>,
}

impl FtabImage {
    /// Look up the first entry matching the 4-byte `tag`.
    #[must_use]
    pub fn find_entry(&self, tag: &[u8; 4]) -> Option<&FtabEntry> {
        self.entries.iter().find(|e| &e.tag == tag)
    }

    /// Borrow the payload bytes for the first entry matching `tag` from the original `bytes`.
    #[must_use]
    pub fn entry_bytes<'a>(&self, bytes: &'a [u8], tag: &[u8; 4]) -> Option<&'a [u8]> {
        let entry = self.find_entry(tag)?;
        let start = entry.offset as usize;
        let end = start.checked_add(entry.len as usize)?;
        bytes.get(start..end)
    }

    /// Build [`LoadRegion`] descriptors for all non-empty entries, rejecting overlapping ranges.
    pub fn to_load_regions(&self, base_addr: u64) -> Result<Vec<LoadRegion>, LoaderError> {
        let mut regions = Vec::new();
        let mut spans: BTreeMap<u64, u64> = BTreeMap::new();
        for entry in &self.entries {
            if entry.len == 0 {
                continue;
            }
            let off = u64::from(entry.offset);
            let len = u64::from(entry.len);
            let vaddr = base_addr
                .checked_add(off)
                .ok_or_else(|| LoaderError::AddressOverflow {
                    context: format!("rebasing FTAB entry `{}`", entry.tag_str),
                })?;
            let end = vaddr
                .checked_add(len)
                .ok_or_else(|| LoaderError::AddressOverflow {
                    context: format!("computing end of FTAB entry `{}`", entry.tag_str),
                })?;
            if let Some((&_ps, &pe)) = spans.range(..=vaddr).next_back()
                && vaddr < pe
            {
                return Err(LoaderError::MalformedSegment {
                    name: entry.tag_str.clone(),
                    reason: format!("FTAB entry overlaps existing range ending at {pe:#x}"),
                });
            }
            if let Some((&ns, &_ne)) = spans.range(vaddr..).next()
                && end > ns
            {
                return Err(LoaderError::MalformedSegment {
                    name: entry.tag_str.clone(),
                    reason: format!("FTAB entry overlaps existing range starting at {ns:#x}"),
                });
            }
            let _prev = spans.insert(vaddr, end);
            regions.push(LoadRegion {
                name: format!("ftab::{}", entry.tag_str),
                file_offset: off,
                file_len: len,
                vaddr,
                mem_len: len,
                perms: Perms::RWX,
                zero_fill: false,
                space: DEFAULT_RAM_SPACE,
            });
        }
        Ok(regions)
    }
}

/// Fast non-allocating check whether `bytes` carries [`FTAB_MAGIC`] at offset `0x20`.
#[must_use]
pub fn looks_like_ftab(bytes: &[u8]) -> bool {
    bytes.len() >= FTAB_HEADER_LEN
        && bytes.get(FTAB_MAGIC_OFFSET..FTAB_MAGIC_OFFSET + 8) == Some(FTAB_MAGIC.as_slice())
}

/// Parse and strictly validate an `FTAB` table-of-contents container.
pub fn parse_ftab(bytes: &[u8]) -> Result<FtabImage, LoaderError> {
    if bytes.len() < FTAB_HEADER_LEN {
        return Err(fw_err(format!(
            "FTAB header truncated (need {FTAB_HEADER_LEN} bytes, got {})",
            bytes.len()
        )));
    }
    if &bytes[FTAB_MAGIC_OFFSET..FTAB_MAGIC_OFFSET + 8] != FTAB_MAGIC {
        return Err(fw_err(
            "invalid FTAB magic at offset 0x20 (expected `rkosftab`)",
        ));
    }
    let generation = read_u32_le(bytes, 0x00)?;
    let valid = read_u32_le(bytes, 0x04)?;
    let aux_offset = read_u32_le(bytes, 0x08)?;
    let aux_len = read_u32_le(bytes, 0x0c)?;
    let reserved_words = [
        read_u32_le(bytes, 0x10)?,
        read_u32_le(bytes, 0x14)?,
        read_u32_le(bytes, 0x18)?,
        read_u32_le(bytes, 0x1c)?,
    ];
    let entry_count = read_u32_le(bytes, 0x28)? as usize;
    let header_reserved = read_u32_le(bytes, 0x2c)?;

    if entry_count > MAX_FTAB_ENTRIES {
        return Err(fw_err(format!(
            "FTAB entry_count {entry_count} exceeds limit {MAX_FTAB_ENTRIES}"
        )));
    }
    let table_bytes =
        entry_count
            .checked_mul(FTAB_ENTRY_SIZE)
            .ok_or_else(|| LoaderError::AddressOverflow {
                context: "computing FTAB entry table size".to_string(),
            })?;
    let table_end =
        FTAB_HEADER_LEN
            .checked_add(table_bytes)
            .ok_or_else(|| LoaderError::AddressOverflow {
                context: "computing FTAB entry table end".to_string(),
            })?;
    if table_end > bytes.len() {
        return Err(fw_err(format!(
            "FTAB entry table [{FTAB_HEADER_LEN:#x}, {table_end:#x}) exceeds input length {:#x}",
            bytes.len()
        )));
    }
    let input_len = bytes.len() as u64;
    if aux_len > 0 {
        let aux_start = u64::from(aux_offset);
        let aux_end = aux_start.checked_add(u64::from(aux_len)).ok_or_else(|| {
            LoaderError::AddressOverflow {
                context: "computing FTAB aux section end".to_string(),
            }
        })?;
        if aux_start < table_end as u64 {
            return Err(fw_err(format!(
                "FTAB aux offset {aux_start:#x} overlaps header/table (ends at {table_end:#x})"
            )));
        }
        if aux_end > input_len {
            return Err(LoaderError::TruncatedSegment {
                name: "ftab::aux".to_string(),
                offset: aux_start,
                end: aux_end,
                input_len,
            });
        }
    }

    let mut entries = Vec::with_capacity(entry_count.min(256));
    for idx in 0..entry_count {
        let base = FTAB_HEADER_LEN + idx * FTAB_ENTRY_SIZE;
        let tag = [
            bytes[base],
            bytes[base + 1],
            bytes[base + 2],
            bytes[base + 3],
        ];
        let offset = read_u32_le(bytes, base + 4)?;
        let len = read_u32_le(bytes, base + 8)?;
        let reserved = read_u32_le(bytes, base + 12)?;
        let tag_end = tag.iter().position(|&b| b == 0).unwrap_or(4);
        let tag_str = String::from_utf8_lossy(&tag[..tag_end]).into_owned();
        let label = if tag_str.is_empty() {
            format!("entry_{idx}")
        } else {
            tag_str.clone()
        };
        if len > 0 {
            let start_u64 = u64::from(offset);
            let end_u64 = start_u64.checked_add(u64::from(len)).ok_or_else(|| {
                LoaderError::AddressOverflow {
                    context: format!("computing FTAB entry `{label}` end offset"),
                }
            })?;
            if start_u64 < table_end as u64 {
                return Err(fw_err(format!(
                    "FTAB entry `{label}` offset {start_u64:#x} overlaps header/table (ends at {table_end:#x})"
                )));
            }
            if end_u64 > input_len {
                return Err(LoaderError::TruncatedSegment {
                    name: format!("ftab::{label}"),
                    offset: start_u64,
                    end: end_u64,
                    input_len,
                });
            }
        }
        entries.push(FtabEntry {
            tag,
            tag_str,
            offset,
            len,
            reserved,
        });
    }

    Ok(FtabImage {
        generation,
        valid,
        aux_offset,
        aux_len,
        reserved_words,
        header_reserved,
        entries,
    })
}

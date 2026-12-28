// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room generic `FWSG` v1 trailing segment-table loader and `MBN` (v3/v5/v6) multi-segment
//! boot image header parser.
//!
//! ## `FWSG` v1 binary layout (little-endian)
//!
//! - `[0..table_offset)`: raw segment payload bytes.
//! - `[table_offset..len - 24)`: `entry_count` contiguous 56-byte entries:
//!   - `0..16`: NUL-padded segment name (UTF-8 lossy, defaults to `fwsg_<idx>` if empty)
//!   - `16..24`: `file_offset` (`u64`)
//!   - `24..32`: `file_size` (`u64`)
//!   - `32..40`: `load_addr` (`u64`)
//!   - `40..48`: `mem_size` (`u64`, `>= file_size` and `> 0`; tail is zero-filled BSS)
//!   - `48..52`: `flags` (`u32`, bitmask of [`FWSG_PERM_READ`], [`FWSG_PERM_WRITE`], [`FWSG_PERM_EXEC`])
//!   - `52..56`: `reserved` (`u32`, must be `0`)
//! - `[len - 24..len)`: 24-byte trailer:
//!   - `0..8`: `table_offset` (`u64`, must equal `len - 24 - entry_count * entry_size`)
//!   - `8..12`: `entry_count` (`u32`, `1..=MAX_FWSG_SEGMENTS`)
//!   - `12..16`: `entry_size` (`u32`, must equal `56`)
//!   - `16..20`: `version` (`u32`, must equal `1`)
//!   - `20..24`: `magic` (`b"fwsg"`)

use std::collections::BTreeMap;

use gndli_core::{DEFAULT_RAM_SPACE, Perms};
use serde::{Deserialize, Serialize};

use crate::error::LoaderError;
use crate::fw_containers::{
    MAX_FW_CONTAINER_BYTES, fw_err, read_cstr_lossy, read_u32_le, read_u64_le,
};
use crate::recipe::LoadRegion;

/// 4-byte ASCII trailer magic identifying an `FWSG` segment table.
pub const FWSG_MAGIC: &[u8; 4] = b"fwsg";

/// Supported `FWSG` trailer format version.
pub const FWSG_VERSION_1: u32 = 1;

/// Fixed size of an `FWSG` v1 segment-table entry in bytes.
pub const FWSG_ENTRY_SIZE: usize = 56;

/// Fixed size of the trailing `FWSG` v1 footer in bytes.
pub const FWSG_TRAILER_SIZE: usize = 24;

/// Maximum number of segments allowed inside a single `FWSG` v1 container.
pub const MAX_FWSG_SEGMENTS: usize = 1024;

/// `FWSG` segment permission bit: readable (matches ELF `PF_R`).
pub const FWSG_PERM_READ: u32 = 4;

/// `FWSG` segment permission bit: writable (matches ELF `PF_W`).
pub const FWSG_PERM_WRITE: u32 = 2;

/// `FWSG` segment permission bit: executable (matches ELF `PF_X`).
pub const FWSG_PERM_EXEC: u32 = 1;

const FWSG_PERM_MASK: u32 = FWSG_PERM_READ | FWSG_PERM_WRITE | FWSG_PERM_EXEC;

/// Fixed header byte size for MBN v3 and MBN v5 images (10 × `u32`).
pub const MBN_V3_V5_HEADER_SIZE: usize = 40;

/// Fixed header byte size for MBN v6 images (12 × `u32`, before variable metadata blocks).
pub const MBN_V6_HEADER_SIZE: usize = 48;

/// Single validated segment entry parsed from an `FWSG` v1 trailer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FwsgSegment {
    /// Segment name (e.g., `".text"`, `"sram0"`).
    pub name: String,
    /// Byte offset inside the `FWSG` image buffer.
    pub file_offset: u64,
    /// Number of initialized bytes (`0` for pure BSS).
    pub file_size: u64,
    /// Target RAM load address.
    pub load_addr: u64,
    /// Total virtual size in bytes (`>= file_size`, `> 0`).
    pub mem_size: u64,
    /// Decoded memory permissions.
    pub perms: Perms,
}

/// Parsed `FWSG` v1 image metadata and ready-to-load [`LoadRegion`] descriptors.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FwsgImage {
    /// Format version (`1`).
    pub version: u32,
    /// Byte offset where the segment table starts.
    pub table_offset: u64,
    /// Parsed segment descriptors in table order.
    pub segments: Vec<FwsgSegment>,
    /// Equivalent [`LoadRegion`] descriptors referencing the original input buffer.
    pub regions: Vec<LoadRegion>,
    /// Lowest segment `load_addr`.
    pub base_addr: u64,
}

/// Input specification used by [`encode_fwsg_v1`] to construct an `FWSG` v1 image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FwsgSegmentSpec<'a> {
    /// Segment name (up to 16 UTF-8 bytes).
    pub name: &'a str,
    /// Target RAM load address.
    pub load_addr: u64,
    /// Total virtual size in bytes (must be `>= data.len()` and `> 0`).
    pub mem_size: u64,
    /// Segment permission bitmask (`FWSG_PERM_*`).
    pub flags: u32,
    /// Initialized payload bytes (empty for pure BSS).
    pub data: &'a [u8],
}

/// Supported MBN boot-image header versions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum MbnVersion {
    /// Version 3 (40-byte header with explicit `image_src` and `image_dest_ptr`).
    V3,
    /// Version 5 (40-byte dual-authority header).
    V5,
    /// Version 6 (48-byte dual-authority header followed by metadata blocks).
    V6,
}

/// Parsed metadata from an MBN v3, v5, or v6 image header.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MbnHeader {
    /// Detected header version (`V3`, `V5`, or `V6`).
    pub version: MbnVersion,
    /// Numeric image identifier (word 0).
    pub image_id: u32,
    /// Fixed header byte size (`40` for v3/v5, `48` for v6).
    pub header_size: u32,
    /// Byte offset of image data relative to the end of the fixed header (v3; `0` for v5/v6).
    pub image_src: u32,
    /// Destination load address in RAM (v3; `0` for v5/v6).
    pub image_dest_ptr: u32,
    /// Declared total image size (`code + signatures + cert chains + metadata`).
    pub image_size: u32,
    /// Declared code/hash-table payload byte length.
    pub code_size: u32,
    /// Signature virtual pointer field.
    pub signature_ptr: u32,
    /// Primary authority signature byte length.
    pub signature_size: u32,
    /// Certificate chain virtual pointer field.
    pub cert_chain_ptr: u32,
    /// Primary authority certificate chain byte length.
    pub cert_chain_size: u32,
    /// Auxiliary authority signature byte length (v5/v6; `0` for v3).
    pub aux_sig_size: u32,
    /// Auxiliary authority certificate chain byte length (v5/v6; `0` for v3).
    pub aux_cert_chain_size: u32,
    /// Auxiliary authority metadata byte length (v6; `0` for v3/v5).
    pub aux_metadata_size: u32,
    /// Primary authority metadata byte length (v6; `0` for v3/v5).
    pub metadata_size: u32,
    /// Computed byte offset of the code/payload bytes from the start of the container.
    pub code_offset: u64,
    /// Total validated container byte length (`header + image_src + image_size`).
    pub total_size: u64,
}

/// Fast check whether `bytes` ends with a structurally consistent `FWSG` v1 trailer.
#[must_use]
pub fn looks_like_fwsg(bytes: &[u8]) -> bool {
    if bytes.len() < FWSG_TRAILER_SIZE {
        return false;
    }
    let t = &bytes[bytes.len() - FWSG_TRAILER_SIZE..];
    if &t[20..24] != FWSG_MAGIC {
        return false;
    }
    let table_offset = u64::from_le_bytes([t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]]);
    let entry_count = u32::from_le_bytes([t[8], t[9], t[10], t[11]]);
    let entry_size = u32::from_le_bytes([t[12], t[13], t[14], t[15]]);
    let version = u32::from_le_bytes([t[16], t[17], t[18], t[19]]);
    if version != FWSG_VERSION_1
        || entry_size as usize != FWSG_ENTRY_SIZE
        || entry_count == 0
        || entry_count as usize > MAX_FWSG_SEGMENTS
    {
        return false;
    }
    let Some(table_bytes) = u64::from(entry_count).checked_mul(FWSG_ENTRY_SIZE as u64) else {
        return false;
    };
    let trailer_start = (bytes.len() - FWSG_TRAILER_SIZE) as u64;
    table_offset.checked_add(table_bytes) == Some(trailer_start)
}

/// Parse and validate an `FWSG` v1 trailing segment table and produce named [`LoadRegion`]s.
pub fn parse_fwsg(bytes: &[u8]) -> Result<FwsgImage, LoaderError> {
    if bytes.len() < FWSG_TRAILER_SIZE {
        return Err(fw_err(format!(
            "FWSG image truncated before {FWSG_TRAILER_SIZE}-byte trailer"
        )));
    }
    let trailer_off = bytes.len() - FWSG_TRAILER_SIZE;
    let trailer = &bytes[trailer_off..];
    if &trailer[20..24] != FWSG_MAGIC {
        return Err(fw_err("invalid FWSG trailer magic (expected `fwsg`)"));
    }
    let table_offset = read_u64_le(trailer, 0)?;
    let entry_count = read_u32_le(trailer, 8)?;
    let entry_size = read_u32_le(trailer, 12)?;
    let version = read_u32_le(trailer, 16)?;
    if version != FWSG_VERSION_1 {
        return Err(fw_err(format!(
            "unsupported FWSG version {version} (expected {FWSG_VERSION_1})"
        )));
    }
    if entry_size as usize != FWSG_ENTRY_SIZE {
        return Err(fw_err(format!(
            "unsupported FWSG entry_size {entry_size} (expected {FWSG_ENTRY_SIZE})"
        )));
    }
    let count = entry_count as usize;
    if count == 0 || count > MAX_FWSG_SEGMENTS {
        return Err(fw_err(format!(
            "FWSG entry_count {entry_count} out of range 1..={MAX_FWSG_SEGMENTS}"
        )));
    }
    let table_bytes = u64::from(entry_count)
        .checked_mul(FWSG_ENTRY_SIZE as u64)
        .ok_or_else(|| LoaderError::AddressOverflow {
            context: "computing FWSG table byte length".to_string(),
        })?;
    let expected_end =
        table_offset
            .checked_add(table_bytes)
            .ok_or_else(|| LoaderError::AddressOverflow {
                context: "computing FWSG table end".to_string(),
            })?;
    if expected_end != trailer_off as u64 {
        return Err(fw_err(format!(
            "FWSG table [{table_offset:#x}, {expected_end:#x}) does not terminate at trailer {trailer_off:#x}"
        )));
    }
    let table_start =
        usize::try_from(table_offset).map_err(|_err| LoaderError::AddressOverflow {
            context: "converting FWSG table_offset to usize".to_string(),
        })?;

    let mut segments = Vec::with_capacity(count);
    let mut regions = Vec::with_capacity(count);
    let mut spans: BTreeMap<u64, u64> = BTreeMap::new();
    let mut file_spans: BTreeMap<u64, u64> = BTreeMap::new();
    let mut total_file_bytes = 0u64;
    let max_file_bytes = table_offset.min(MAX_FW_CONTAINER_BYTES as u64);
    let mut base_addr = u64::MAX;

    for idx in 0..count {
        let off = table_start + idx * FWSG_ENTRY_SIZE;
        let ent = &bytes[off..off + FWSG_ENTRY_SIZE];
        let raw_name = read_cstr_lossy(&ent[0..16]);
        let name = if raw_name.is_empty() {
            format!("fwsg_{idx}")
        } else {
            raw_name
        };
        let file_offset = read_u64_le(ent, 16)?;
        let file_size = read_u64_le(ent, 24)?;
        let load_addr = read_u64_le(ent, 32)?;
        let mem_size = read_u64_le(ent, 40)?;
        let flags = read_u32_le(ent, 48)?;
        let reserved = read_u32_le(ent, 52)?;

        if reserved != 0 {
            return Err(LoaderError::MalformedSegment {
                name,
                reason: format!("FWSG reserved field must be 0, got {reserved:#x}"),
            });
        }
        if (flags & !FWSG_PERM_MASK) != 0 {
            return Err(LoaderError::MalformedSegment {
                name,
                reason: format!("FWSG unknown permission bits in flags {flags:#x}"),
            });
        }
        if mem_size == 0 {
            return Err(LoaderError::MalformedSegment {
                name,
                reason: "FWSG segment mem_size must be > 0".to_string(),
            });
        }
        if file_size > mem_size {
            return Err(LoaderError::MalformedSegment {
                name,
                reason: format!("FWSG file_size ({file_size:#x}) exceeds mem_size ({mem_size:#x})"),
            });
        }
        let file_end =
            file_offset
                .checked_add(file_size)
                .ok_or_else(|| LoaderError::AddressOverflow {
                    context: format!("computing FWSG file end for `{name}`"),
                })?;
        if file_end > table_offset {
            return Err(LoaderError::TruncatedSegment {
                name,
                offset: file_offset,
                end: file_end,
                input_len: table_offset,
            });
        }
        if file_size > 0 {
            if let Some((&_ps, &pe)) = file_spans.range(..=file_offset).next_back()
                && file_offset < pe
            {
                return Err(LoaderError::MalformedSegment {
                    name,
                    reason: format!("FWSG file range aliases existing slice ending at {pe:#x}"),
                });
            }
            if let Some((&ns, &_ne)) = file_spans.range(file_offset..).next()
                && file_end > ns
            {
                return Err(LoaderError::MalformedSegment {
                    name,
                    reason: format!("FWSG file range aliases existing slice starting at {ns:#x}"),
                });
            }
            let next_total = total_file_bytes.checked_add(file_size).ok_or_else(|| {
                LoaderError::AddressOverflow {
                    context: format!("summing FWSG file sizes for `{name}`"),
                }
            })?;
            if next_total > max_file_bytes {
                return Err(LoaderError::MalformedSegment {
                    name,
                    reason: format!(
                        "FWSG cumulative file_size ({next_total:#x}) exceeds limit ({max_file_bytes:#x})"
                    ),
                });
            }
            total_file_bytes = next_total;
            let _prev_f = file_spans.insert(file_offset, file_end);
        }
        let mem_end =
            load_addr
                .checked_add(mem_size)
                .ok_or_else(|| LoaderError::AddressOverflow {
                    context: format!("computing FWSG memory end for `{name}`"),
                })?;
        if let Some((&_prev_start, &prev_end)) = spans.range(..=load_addr).next_back()
            && load_addr < prev_end
        {
            return Err(LoaderError::MalformedSegment {
                name,
                reason: format!("FWSG segment overlaps existing range ending at {prev_end:#x}"),
            });
        }
        if let Some((&next_start, &_next_end)) = spans.range(load_addr..).next()
            && mem_end > next_start
        {
            return Err(LoaderError::MalformedSegment {
                name,
                reason: format!("FWSG segment overlaps existing range starting at {next_start:#x}"),
            });
        }
        let _prev = spans.insert(load_addr, mem_end);

        let perms = decode_fwsg_perms(flags);
        base_addr = base_addr.min(load_addr);
        regions.push(LoadRegion {
            name: name.clone(),
            file_offset,
            file_len: file_size,
            vaddr: load_addr,
            mem_len: mem_size,
            perms,
            zero_fill: mem_size > file_size,
            space: DEFAULT_RAM_SPACE,
        });
        segments.push(FwsgSegment {
            name,
            file_offset,
            file_size,
            load_addr,
            mem_size,
            perms,
        });
    }

    Ok(FwsgImage {
        version,
        table_offset,
        segments,
        regions,
        base_addr,
    })
}

/// Encode a slice of [`FwsgSegmentSpec`] descriptors into a valid `FWSG` v1 binary image.
pub fn encode_fwsg_v1(specs: &[FwsgSegmentSpec<'_>]) -> Result<Vec<u8>, LoaderError> {
    if specs.is_empty() || specs.len() > MAX_FWSG_SEGMENTS {
        return Err(fw_err(format!(
            "FWSG segment count {} out of range 1..={MAX_FWSG_SEGMENTS}",
            specs.len()
        )));
    }
    let mut out = Vec::new();
    let mut offsets = Vec::with_capacity(specs.len());
    for spec in specs {
        if spec.name.len() > 16 {
            return Err(fw_err(format!(
                "FWSG segment name `{}` exceeds 16 bytes",
                spec.name
            )));
        }
        if spec.mem_size == 0 || (spec.data.len() as u64) > spec.mem_size {
            return Err(fw_err(format!(
                "FWSG segment `{}` has invalid mem_size/data length",
                spec.name
            )));
        }
        if (spec.flags & !FWSG_PERM_MASK) != 0 {
            return Err(fw_err(format!(
                "FWSG segment `{}` has unknown permission bits {:#x}",
                spec.name, spec.flags
            )));
        }
        offsets.push(out.len() as u64);
        out.extend_from_slice(spec.data);
    }
    let table_offset = out.len() as u64;
    for (spec, file_offset) in specs.iter().zip(offsets) {
        let mut name_buf = [0u8; 16];
        name_buf[..spec.name.len()].copy_from_slice(spec.name.as_bytes());
        out.extend_from_slice(&name_buf);
        out.extend_from_slice(&file_offset.to_le_bytes());
        out.extend_from_slice(&(spec.data.len() as u64).to_le_bytes());
        out.extend_from_slice(&spec.load_addr.to_le_bytes());
        out.extend_from_slice(&spec.mem_size.to_le_bytes());
        out.extend_from_slice(&spec.flags.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
    }
    out.extend_from_slice(&table_offset.to_le_bytes());
    out.extend_from_slice(&(specs.len() as u32).to_le_bytes());
    out.extend_from_slice(&(FWSG_ENTRY_SIZE as u32).to_le_bytes());
    out.extend_from_slice(&FWSG_VERSION_1.to_le_bytes());
    out.extend_from_slice(FWSG_MAGIC);
    Ok(out)
}

/// Conservative sniff check for standalone MBN v3/v5/v6 images.
///
/// Because MBN lacks a dedicated magic tag, this requires an exact total-size match against
/// `bytes.len()`, a non-zero `code_size`, a small `image_id` (`<= 0x100`), and plausible signature
/// and certificate-chain lengths to avoid false positives on arbitrary raw binaries.
#[must_use]
pub fn looks_like_mbn(bytes: &[u8]) -> bool {
    if bytes.len() < MBN_V3_V5_HEADER_SIZE {
        return false;
    }
    let Ok(hdr) = parse_mbn(bytes) else {
        return false;
    };
    let max_sig = 16_384u32;
    let max_cert = 65_536u32;
    let max_meta = 65_536u32;
    hdr.image_id <= 0x100
        && hdr.code_size > 0
        && hdr.total_size == bytes.len() as u64
        && hdr.signature_size <= max_sig
        && hdr.aux_sig_size <= max_sig
        && hdr.cert_chain_size <= max_cert
        && hdr.aux_cert_chain_size <= max_cert
        && hdr.metadata_size <= max_meta
        && hdr.aux_metadata_size <= max_meta
        && (hdr.version != MbnVersion::V3 || (hdr.image_dest_ptr & 3) == 0)
}

/// Parse and validate an MBN v3, v5, or v6 image header from `bytes`.
pub fn parse_mbn(bytes: &[u8]) -> Result<MbnHeader, LoaderError> {
    if bytes.len() < MBN_V3_V5_HEADER_SIZE {
        return Err(fw_err(format!(
            "MBN header truncated (need at least {MBN_V3_V5_HEADER_SIZE} bytes, got {})",
            bytes.len()
        )));
    }
    let image_id = read_u32_le(bytes, 0)?;
    let raw_version = read_u32_le(bytes, 4)?;
    let version = match raw_version {
        3 => MbnVersion::V3,
        5 => MbnVersion::V5,
        6 => MbnVersion::V6,
        other => {
            return Err(fw_err(format!(
                "unsupported MBN header version {other} (expected 3, 5, or 6)"
            )));
        }
    };
    let header_size = match version {
        MbnVersion::V3 | MbnVersion::V5 => MBN_V3_V5_HEADER_SIZE as u32,
        MbnVersion::V6 => MBN_V6_HEADER_SIZE as u32,
    };
    if bytes.len() < header_size as usize {
        return Err(fw_err(format!(
            "MBN v{raw_version} header truncated (need {header_size} bytes, got {})",
            bytes.len()
        )));
    }
    let word2 = read_u32_le(bytes, 8)?;
    let word3 = read_u32_le(bytes, 12)?;
    let image_size = read_u32_le(bytes, 16)?;
    let code_size = read_u32_le(bytes, 20)?;
    let signature_ptr = read_u32_le(bytes, 24)?;
    let signature_size = read_u32_le(bytes, 28)?;
    let cert_chain_ptr = read_u32_le(bytes, 32)?;
    let cert_chain_size = read_u32_le(bytes, 36)?;

    let (image_src, image_dest_ptr, aux_sig_size, aux_cert_chain_size) = match version {
        MbnVersion::V3 => (word2, word3, 0, 0),
        MbnVersion::V5 | MbnVersion::V6 => (0, 0, word2, word3),
    };
    let (aux_metadata_size, metadata_size) = match version {
        MbnVersion::V6 => (read_u32_le(bytes, 40)?, read_u32_le(bytes, 44)?),
        MbnVersion::V3 | MbnVersion::V5 => (0, 0),
    };

    let sum = [
        code_size,
        signature_size,
        cert_chain_size,
        aux_sig_size,
        aux_cert_chain_size,
        aux_metadata_size,
        metadata_size,
    ]
    .into_iter()
    .try_fold(0u64, |acc, v| acc.checked_add(u64::from(v)))
    .ok_or_else(|| LoaderError::AddressOverflow {
        context: "summing MBN component sizes".to_string(),
    })?;
    if sum != u64::from(image_size) {
        return Err(fw_err(format!(
            "MBN v{raw_version} image_size ({image_size:#x}) disagrees with component sum ({sum:#x})"
        )));
    }
    if image_size == 0 {
        return Err(fw_err(format!(
            "MBN v{raw_version} image_size must be non-zero"
        )));
    }

    let code_offset = match version {
        MbnVersion::V3 => u64::from(header_size) + u64::from(image_src),
        MbnVersion::V5 => u64::from(header_size),
        MbnVersion::V6 => {
            u64::from(header_size) + u64::from(aux_metadata_size) + u64::from(metadata_size)
        }
    };
    let total_size = u64::from(header_size)
        .checked_add(u64::from(image_src))
        .and_then(|v| v.checked_add(u64::from(image_size)))
        .ok_or_else(|| LoaderError::AddressOverflow {
            context: "computing MBN total container size".to_string(),
        })?;
    let input_len = bytes.len() as u64;
    if total_size > input_len {
        return Err(LoaderError::TruncatedSegment {
            name: format!("mbn_v{raw_version}"),
            offset: 0,
            end: total_size,
            input_len,
        });
    }

    Ok(MbnHeader {
        version,
        image_id,
        header_size,
        image_src,
        image_dest_ptr,
        image_size,
        code_size,
        signature_ptr,
        signature_size,
        cert_chain_ptr,
        cert_chain_size,
        aux_sig_size,
        aux_cert_chain_size,
        aux_metadata_size,
        metadata_size,
        code_offset,
        total_size,
    })
}

fn decode_fwsg_perms(flags: u32) -> Perms {
    let mut perms = Perms::empty();
    if (flags & FWSG_PERM_READ) != 0 {
        perms |= Perms::READ;
    }
    if (flags & FWSG_PERM_WRITE) != 0 {
        perms |= Perms::WRITE;
    }
    if (flags & FWSG_PERM_EXEC) != 0 {
        perms |= Perms::EXECUTE;
    }
    perms
}

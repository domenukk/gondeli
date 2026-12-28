//! Clean-room U-Boot Flattened Image Tree (FIT) / Flattened Device Tree (FDT v16/v17) parser.
//!
//! Strictly bounds-checked, deterministic (`BTreeMap`), `#![forbid(unsafe_code)]`,
//! `wasm32-unknown-unknown`-clean, and capped against nesting/node/expansion bombs.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::bps::crc32;
use crate::error::LoaderError;
use crate::transform::MAX_TRANSFORM_BYTES;

/// Flattened Device Tree (FDT) header magic (`0xd00dfeed`, big-endian).
pub const FDT_MAGIC: u32 = 0xd00d_feed;

const FDT_HEADER_LEN_V16: usize = 36;
const FDT_HEADER_LEN_V17: usize = 40;
const FDT_MIN_VERSION: u32 = 16;
const FDT_MAX_SUPPORTED_COMP_VERSION: u32 = 17;

const FDT_BEGIN_NODE: u32 = 1;
const FDT_END_NODE: u32 = 2;
const FDT_PROP: u32 = 3;
const FDT_NOP: u32 = 4;
const FDT_END: u32 = 9;

const MAX_FDT_DEPTH: usize = 32;
const MAX_FDT_NODES: usize = 4_096;
const MAX_FDT_PROPS: usize = 16_384;
const MAX_FDT_TOKENS: usize = 1_048_576;
const MAX_FDT_NAME_LEN: usize = 256;
const MAX_FIT_HASHED_BYTES: usize = MAX_TRANSFORM_BYTES * 4;

#[derive(Default)]
struct FitHashCache {
    sha256: BTreeMap<(usize, usize), [u8; 32]>,
    crc32: BTreeMap<(usize, usize), u32>,
    total_hashed_bytes: usize,
}

impl FitHashCache {
    fn account(&mut self, len: usize) -> Result<(), LoaderError> {
        let next = self
            .total_hashed_bytes
            .checked_add(len)
            .ok_or_else(|| ferr("FIT total hashed payload bytes overflow"))?;
        if next > MAX_FIT_HASHED_BYTES {
            return Err(ferr(format!(
                "FIT total hashed payload bytes exceed limit {MAX_FIT_HASHED_BYTES}"
            )));
        }
        self.total_hashed_bytes = next;
        Ok(())
    }

    fn sha256(&mut self, off: usize, payload: &[u8]) -> Result<[u8; 32], LoaderError> {
        let key = (off, payload.len());
        if let Some(&digest) = self.sha256.get(&key) {
            return Ok(digest);
        }
        self.account(payload.len())?;
        let digest: [u8; 32] = Sha256::digest(payload).into();
        let _prev = self.sha256.insert(key, digest);
        Ok(digest)
    }

    fn crc32(&mut self, off: usize, payload: &[u8]) -> Result<u32, LoaderError> {
        let key = (off, payload.len());
        if let Some(&digest) = self.crc32.get(&key) {
            return Ok(digest);
        }
        self.account(payload.len())?;
        let digest = crc32(payload);
        let _prev = self.crc32.insert(key, digest);
        Ok(digest)
    }
}

fn ferr(msg: impl Into<String>) -> LoaderError {
    LoaderError::Transform(msg.into())
}

fn read_be_u32(bytes: &[u8], off: usize) -> Result<u32, LoaderError> {
    let end = off
        .checked_add(4)
        .ok_or_else(|| ferr("FDT offset overflow"))?;
    let s = bytes
        .get(off..end)
        .ok_or_else(|| ferr("FDT truncated while reading u32"))?;
    Ok(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_be_addr(raw: &[u8]) -> Option<u64> {
    match raw.len() {
        4 => Some(u64::from(u32::from_be_bytes([
            raw[0], raw[1], raw[2], raw[3],
        ]))),
        8 => Some(u64::from_be_bytes([
            raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
        ])),
        _ => None,
    }
}

fn align4(pos: usize) -> Result<usize, LoaderError> {
    pos.checked_add(3)
        .map(|v| v & !3)
        .ok_or_else(|| ferr("FDT alignment overflow"))
}

fn decode_cstr_lossy(raw: &[u8]) -> String {
    let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    String::from_utf8_lossy(&raw[..end]).into_owned()
}

fn read_cstr_bounded(
    buf: &[u8],
    start: usize,
    label: &str,
) -> Result<(String, usize), LoaderError> {
    if start >= buf.len() {
        return Err(ferr(format!("FDT {label} offset out of bounds")));
    }
    let limit = start.saturating_add(MAX_FDT_NAME_LEN + 1).min(buf.len());
    let slice = &buf[start..limit];
    let nul = slice.iter().position(|&b| b == 0).ok_or_else(|| {
        ferr(format!(
            "FDT {label} missing NUL terminator or exceeds {MAX_FDT_NAME_LEN} bytes"
        ))
    })?;
    let text = String::from_utf8_lossy(&slice[..nul]).into_owned();
    Ok((text, start + nul + 1))
}

/// Hash child node metadata recorded under a FIT subimage (e.g., `hash-1`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FitHash {
    /// Child node name (e.g., `"hash-1"`).
    pub node_name: String,
    /// Algorithm identifier (e.g., `"sha256"`, `"crc32"`).
    pub algo: String,
    /// Expected digest bytes stored in the FDT node.
    pub value: Vec<u8>,
    /// `true` when the algorithm is supported (`sha256` or `crc32`) and matched the payload.
    /// Unsupported algorithms remain `false` (never silently claimed verified).
    pub verified: bool,
}

/// Descriptor for a single subimage node directly under `/images/<name>`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FitSubimage {
    /// Subimage node name (e.g., `"kernel-1"`, `"fdt-1"`, `"ramdisk-1"`).
    pub name: String,
    /// Optional `description` property.
    pub description: Option<String>,
    /// Optional `type` property (e.g., `"kernel"`, `"firmware"`, `"ramdisk"`, `"flat_dt"`).
    pub image_type: Option<String>,
    /// Optional `arch` property (e.g., `"arm64"`, `"arm"`, `"riscv"`, `"x86_64"`).
    pub arch: Option<String>,
    /// Optional `os` property (e.g., `"linux"`, `"u-boot"`).
    pub os: Option<String>,
    /// Optional `compression` property (e.g., `"none"`, `"gzip"`, `"zlib"`).
    pub compression: Option<String>,
    /// Optional `load` address (`u32` or `u64` BE).
    pub load_addr: Option<u64>,
    /// Optional `entry` address (`u32` or `u64` BE).
    pub entry_point: Option<u64>,
    /// Starting byte offset of the payload inside the source FIT buffer.
    pub data_offset: usize,
    /// Exact payload length in bytes.
    pub data_len: usize,
    /// `true` when data was referenced via `data-position` / `data-offset` outside the FDT struct.
    pub is_external: bool,
    /// Integrity hash nodes attached to this subimage.
    pub hashes: Vec<FitHash>,
}

/// Parsed summary of a U-Boot FIT (or generic FDT) container.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FitImage {
    /// Optional root `description` property.
    pub description: Option<String>,
    /// Declared `totalsize` from the FDT header.
    pub total_size: u32,
    /// FDT format version (`>= 16`).
    pub version: u32,
    /// Optional default configuration name from `/configurations/default`.
    pub default_config: Option<String>,
    /// Total FDT nodes visited during parsing.
    pub node_count: usize,
    /// Subimages under `/images/<name>`, keyed deterministically by node name.
    pub images: BTreeMap<String, FitSubimage>,
}

#[derive(Default)]
struct PendingHash {
    node_name: String,
    algo: Option<String>,
    value: Option<Vec<u8>>,
}

struct PendingSubimage {
    name: String,
    description: Option<String>,
    image_type: Option<String>,
    arch: Option<String>,
    os: Option<String>,
    compression: Option<String>,
    load_addr: Option<u64>,
    entry_point: Option<u64>,
    inline_data: Option<(usize, usize)>,
    ext_position: Option<usize>,
    ext_offset: Option<usize>,
    ext_size: Option<usize>,
    hashes: Vec<FitHash>,
}

impl PendingSubimage {
    fn new(name: String) -> Self {
        Self {
            name,
            description: None,
            image_type: None,
            arch: None,
            os: None,
            compression: None,
            load_addr: None,
            entry_point: None,
            inline_data: None,
            ext_position: None,
            ext_offset: None,
            ext_size: None,
            hashes: Vec::new(),
        }
    }

    fn finalize(
        mut self,
        full_bytes: &[u8],
        fdt_totalsize: usize,
        hash_cache: &mut FitHashCache,
    ) -> Result<FitSubimage, LoaderError> {
        let (data_offset, data_len, is_external) = if let Some((off, len)) = self.inline_data {
            (off, len, false)
        } else if let Some(size) = self.ext_size {
            let off = if let Some(pos) = self.ext_position {
                pos
            } else if let Some(rel) = self.ext_offset {
                let aligned_end = align4(fdt_totalsize)?;
                aligned_end
                    .checked_add(rel)
                    .ok_or_else(|| ferr("FIT external data-offset overflow"))?
            } else {
                return Err(ferr(format!(
                    "FIT image `{}` specifies data-size without data-position or data-offset",
                    self.name
                )));
            };
            if size > MAX_TRANSFORM_BYTES {
                return Err(ferr(format!(
                    "FIT image `{}` data-size {size} exceeds MAX_TRANSFORM_BYTES",
                    self.name
                )));
            }
            let end = off
                .checked_add(size)
                .ok_or_else(|| ferr("FIT external data range overflow"))?;
            if end > full_bytes.len() {
                return Err(ferr(format!(
                    "FIT image `{}` external data [{off:#x}, {end:#x}) exceeds buffer length {:#x}",
                    self.name,
                    full_bytes.len()
                )));
            }
            (off, size, true)
        } else {
            return Err(ferr(format!(
                "FIT image `{}` is missing `data` or external data descriptor",
                self.name
            )));
        };

        let payload = full_bytes
            .get(data_offset..data_offset + data_len)
            .ok_or_else(|| ferr(format!("FIT image `{}` payload out of bounds", self.name)))?;

        for h in &mut self.hashes {
            match h.algo.to_ascii_lowercase().as_str() {
                "sha256" => {
                    if h.value.len() != 32 {
                        return Err(ferr(format!(
                            "FIT image `{}` hash `{}` has invalid sha256 length {}",
                            self.name,
                            h.node_name,
                            h.value.len()
                        )));
                    }
                    let actual = hash_cache.sha256(data_offset, payload)?;
                    if actual.as_slice() != h.value.as_slice() {
                        return Err(ferr(format!(
                            "FIT image `{}` sha256 mismatch in `{}`",
                            self.name, h.node_name
                        )));
                    }
                    h.verified = true;
                }
                "crc32" => {
                    if h.value.len() != 4 {
                        return Err(ferr(format!(
                            "FIT image `{}` hash `{}` has invalid crc32 length {}",
                            self.name,
                            h.node_name,
                            h.value.len()
                        )));
                    }
                    let expected =
                        u32::from_be_bytes([h.value[0], h.value[1], h.value[2], h.value[3]]);
                    let actual = hash_cache.crc32(data_offset, payload)?;
                    if actual != expected {
                        return Err(ferr(format!(
                            "FIT image `{}` crc32 mismatch in `{}`: expected {expected:#010x}, got {actual:#010x}",
                            self.name, h.node_name
                        )));
                    }
                    h.verified = true;
                }
                _ => {
                    h.verified = false;
                }
            }
        }

        Ok(FitSubimage {
            name: self.name,
            description: self.description,
            image_type: self.image_type,
            arch: self.arch,
            os: self.os,
            compression: self.compression,
            load_addr: self.load_addr,
            entry_point: self.entry_point,
            data_offset,
            data_len,
            is_external,
            hashes: self.hashes,
        })
    }
}

/// Parse and validate a Flattened Device Tree / U-Boot FIT container, verifying any attached
/// `sha256` or `crc32` subimage hash nodes.
pub fn parse_fit(bytes: &[u8]) -> Result<FitImage, LoaderError> {
    if bytes.len() < FDT_HEADER_LEN_V16 {
        return Err(ferr("FDT/FIT image truncated before header"));
    }
    let magic = read_be_u32(bytes, 0)?;
    if magic != FDT_MAGIC {
        return Err(ferr(format!(
            "invalid FDT/FIT magic {magic:#010x} (expected {FDT_MAGIC:#010x})"
        )));
    }
    let total_size = read_be_u32(bytes, 4)?;
    let off_dt_struct = read_be_u32(bytes, 8)? as usize;
    let off_dt_strings = read_be_u32(bytes, 12)? as usize;
    let off_mem_rsvmap = read_be_u32(bytes, 16)? as usize;
    let version = read_be_u32(bytes, 20)?;
    let last_comp_version = read_be_u32(bytes, 24)?;
    let _boot_cpuid_phys = read_be_u32(bytes, 28)?;
    let size_dt_strings = read_be_u32(bytes, 32)? as usize;

    if version < FDT_MIN_VERSION
        || last_comp_version > version
        || last_comp_version > FDT_MAX_SUPPORTED_COMP_VERSION
    {
        return Err(ferr(format!(
            "unsupported FDT version {version} (last_comp={last_comp_version})"
        )));
    }
    let hdr_len = if version >= 17 {
        FDT_HEADER_LEN_V17
    } else {
        FDT_HEADER_LEN_V16
    };
    if bytes.len() < hdr_len {
        return Err(ferr("FDT/FIT image truncated before v17 header"));
    }
    let total_usize = total_size as usize;
    if total_usize < hdr_len || total_usize > bytes.len() {
        return Err(ferr(format!(
            "FDT totalsize {total_usize} out of range [{hdr_len}, {}]",
            bytes.len()
        )));
    }
    if total_usize > MAX_TRANSFORM_BYTES {
        return Err(ferr("FDT totalsize exceeds MAX_TRANSFORM_BYTES"));
    }
    if off_dt_struct < hdr_len || off_dt_strings < hdr_len || off_mem_rsvmap < hdr_len {
        return Err(ferr("FDT block offset overlaps header"));
    }
    if off_dt_struct > total_usize || off_dt_strings > total_usize || off_mem_rsvmap > total_usize {
        return Err(ferr("FDT block offset exceeds totalsize"));
    }
    if !off_dt_struct.is_multiple_of(4) || !off_mem_rsvmap.is_multiple_of(8) {
        return Err(ferr("FDT block offset is misaligned"));
    }
    let strings_end = off_dt_strings
        .checked_add(size_dt_strings)
        .ok_or_else(|| ferr("FDT strings block overflow"))?;
    if strings_end > total_usize {
        return Err(ferr("FDT strings block exceeds totalsize"));
    }
    let struct_end = if version >= 17 {
        let size_dt_struct = read_be_u32(bytes, 36)? as usize;
        if !size_dt_struct.is_multiple_of(4) {
            return Err(ferr("FDT size_dt_struct is not 4-byte aligned"));
        }
        let end = off_dt_struct
            .checked_add(size_dt_struct)
            .ok_or_else(|| ferr("FDT struct block overflow"))?;
        if end > total_usize {
            return Err(ferr("FDT struct block exceeds totalsize"));
        }
        end
    } else {
        total_usize
    };

    let strings = &bytes[off_dt_strings..strings_end];
    let mut pos = off_dt_struct;
    let mut stack: Vec<String> = Vec::new();
    let mut node_count = 0usize;
    let mut prop_count = 0usize;
    let mut token_count = 0usize;
    let mut description: Option<String> = None;
    let mut default_config: Option<String> = None;
    let mut images: BTreeMap<String, FitSubimage> = BTreeMap::new();
    let mut cur_image: Option<PendingSubimage> = None;
    let mut cur_hash: Option<PendingHash> = None;
    let mut hash_cache = FitHashCache::default();
    let mut saw_end = false;
    let mut saw_root = false;

    while pos < struct_end {
        token_count += 1;
        if token_count > MAX_FDT_TOKENS {
            return Err(ferr("FDT token count exceeds limit"));
        }
        if pos + 4 > struct_end {
            return Err(ferr("FDT truncated token in structure block"));
        }
        let token = read_be_u32(bytes, pos)?;
        pos += 4;
        match token {
            FDT_NOP => {}
            FDT_BEGIN_NODE => {
                if saw_root && stack.is_empty() {
                    return Err(ferr("FDT contains multiple root nodes"));
                }
                node_count += 1;
                if node_count > MAX_FDT_NODES {
                    return Err(ferr("FDT node count exceeds limit"));
                }
                if stack.len() >= MAX_FDT_DEPTH {
                    return Err(ferr("FDT nesting depth exceeds limit"));
                }
                let (name, after_nul) = read_cstr_bounded(&bytes[..struct_end], pos, "node name")?;
                pos = align4(after_nul)?;
                if pos > struct_end {
                    return Err(ferr("FDT node name padding exceeds structure block"));
                }
                if stack.is_empty() {
                    if !name.is_empty() {
                        return Err(ferr("FDT root node must have empty name"));
                    }
                    saw_root = true;
                } else if stack.len() == 2 && stack[1] == "images" {
                    if name.is_empty() || images.contains_key(&name) {
                        return Err(ferr(format!(
                            "invalid or duplicate FIT image node `{name}`"
                        )));
                    }
                    cur_image = Some(PendingSubimage::new(name.clone()));
                } else if stack.len() == 3
                    && stack[1] == "images"
                    && (name == "hash" || name.starts_with("hash-") || name.starts_with("hash@"))
                {
                    cur_hash = Some(PendingHash {
                        node_name: name.clone(),
                        algo: None,
                        value: None,
                    });
                }
                stack.push(name);
            }
            FDT_END_NODE => {
                let Some(_closed) = stack.pop() else {
                    return Err(ferr("FDT unmatched FDT_END_NODE token"));
                };
                if stack.len() == 3
                    && let Some(ph) = cur_hash.take()
                {
                    let Some(algo) = ph.algo.filter(|a| !a.is_empty()) else {
                        return Err(ferr(format!(
                            "FIT hash node `{}` is missing required `algo` property",
                            ph.node_name
                        )));
                    };
                    let Some(value) = ph.value else {
                        return Err(ferr(format!(
                            "FIT hash node `{}` is missing required `value` property",
                            ph.node_name
                        )));
                    };
                    if let Some(img) = cur_image.as_mut() {
                        img.hashes.push(FitHash {
                            node_name: ph.node_name,
                            algo,
                            value,
                            verified: false,
                        });
                    }
                } else if stack.len() == 2
                    && let Some(pending) = cur_image.take()
                {
                    let sub = pending.finalize(bytes, total_usize, &mut hash_cache)?;
                    let _prev = images.insert(sub.name.clone(), sub);
                }
            }
            FDT_PROP => {
                if stack.is_empty() {
                    return Err(ferr("FDT property appears outside any node"));
                }
                prop_count += 1;
                if prop_count > MAX_FDT_PROPS {
                    return Err(ferr("FDT property count exceeds limit"));
                }
                if pos + 8 > struct_end {
                    return Err(ferr("FDT truncated property header"));
                }
                let val_len = read_be_u32(bytes, pos)? as usize;
                let name_off = read_be_u32(bytes, pos + 4)? as usize;
                pos += 8;
                if val_len > MAX_TRANSFORM_BYTES {
                    return Err(ferr("FDT property value exceeds MAX_TRANSFORM_BYTES"));
                }
                let val_end = pos
                    .checked_add(val_len)
                    .ok_or_else(|| ferr("FDT property length overflow"))?;
                if val_end > struct_end {
                    return Err(ferr("FDT property value exceeds structure block"));
                }
                let val_off = pos;
                let val = &bytes[val_off..val_end];
                pos = align4(val_end)?;
                if pos > struct_end {
                    return Err(ferr("FDT property padding exceeds structure block"));
                }
                let (prop_name, _after) = read_cstr_bounded(strings, name_off, "property name")?;

                if stack.len() == 1 && prop_name == "description" {
                    description = Some(decode_cstr_lossy(val));
                } else if stack.len() == 2 && stack[1] == "configurations" && prop_name == "default"
                {
                    default_config = Some(decode_cstr_lossy(val));
                } else if stack.len() == 3
                    && let Some(img) = cur_image.as_mut()
                {
                    apply_subimage_prop(img, &prop_name, val_off, val)?;
                } else if stack.len() == 4
                    && let Some(ph) = cur_hash.as_mut()
                {
                    if prop_name == "algo" {
                        ph.algo = Some(decode_cstr_lossy(val));
                    } else if prop_name == "value" {
                        ph.value = Some(val.to_vec());
                    }
                }
            }
            FDT_END => {
                if !stack.is_empty() {
                    return Err(ferr("FDT_END reached with unclosed nodes"));
                }
                saw_end = true;
                break;
            }
            other => {
                return Err(ferr(format!("FDT unknown structure token {other:#010x}")));
            }
        }
    }

    if !saw_end {
        return Err(ferr("FDT missing terminating FDT_END token"));
    }

    Ok(FitImage {
        description,
        total_size,
        version,
        default_config,
        node_count,
        images,
    })
}

fn apply_subimage_prop(
    img: &mut PendingSubimage,
    prop_name: &str,
    val_off: usize,
    val: &[u8],
) -> Result<(), LoaderError> {
    match prop_name {
        "description" => img.description = Some(decode_cstr_lossy(val)),
        "type" => img.image_type = Some(decode_cstr_lossy(val)),
        "arch" => img.arch = Some(decode_cstr_lossy(val)),
        "os" => img.os = Some(decode_cstr_lossy(val)),
        "compression" => img.compression = Some(decode_cstr_lossy(val)),
        "load" => img.load_addr = read_be_addr(val),
        "entry" => img.entry_point = read_be_addr(val),
        "data" => img.inline_data = Some((val_off, val.len())),
        "data-position" => {
            let v = read_be_addr(val)
                .ok_or_else(|| ferr("FIT `data-position` must be 4 or 8 bytes"))?;
            img.ext_position =
                Some(usize::try_from(v).map_err(|_err| ferr("FIT `data-position` exceeds usize"))?);
        }
        "data-offset" => {
            let v =
                read_be_addr(val).ok_or_else(|| ferr("FIT `data-offset` must be 4 or 8 bytes"))?;
            img.ext_offset =
                Some(usize::try_from(v).map_err(|_err| ferr("FIT `data-offset` exceeds usize"))?);
        }
        "data-size" => {
            let v =
                read_be_addr(val).ok_or_else(|| ferr("FIT `data-size` must be 4 or 8 bytes"))?;
            img.ext_size =
                Some(usize::try_from(v).map_err(|_err| ferr("FIT `data-size` exceeds usize"))?);
        }
        _ => {}
    }
    Ok(())
}

/// Parse `bytes` as a FIT container and extract a single subimage payload (selecting `image_name`
/// if provided, else the first `kernel`, else `firmware`, else the first image in sorted order).
pub fn extract_fit_image(
    bytes: &[u8],
    image_name: Option<&str>,
) -> Result<(FitSubimage, Vec<u8>), LoaderError> {
    let fit = parse_fit(bytes)?;
    let chosen = if let Some(name) = image_name {
        fit.images
            .get(name)
            .cloned()
            .ok_or_else(|| ferr(format!("FIT subimage `{name}` not found")))?
    } else {
        fit.images
            .values()
            .find(|img| img.image_type.as_deref() == Some("kernel"))
            .or_else(|| {
                fit.images
                    .values()
                    .find(|img| img.image_type.as_deref() == Some("firmware"))
            })
            .or_else(|| fit.images.values().next())
            .cloned()
            .ok_or_else(|| ferr("FIT container contains no `/images/*` subimages"))?
    };
    let slice = bytes
        .get(chosen.data_offset..chosen.data_offset + chosen.data_len)
        .ok_or_else(|| ferr("FIT subimage slice out of bounds"))?;
    Ok((chosen, slice.to_vec()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_cache_deduplicates_and_enforces_byte_budget() {
        let mut cache = FitHashCache::default();
        let data = b"repeatable payload";
        let d1 = cache.sha256(0x40, data).expect("sha1");
        let d2 = cache.sha256(0x40, data).expect("sha2 cached");
        assert_eq!(d1, d2);
        assert_eq!(cache.total_hashed_bytes, data.len());

        let c1 = cache.crc32(0x40, data).expect("crc1");
        let c2 = cache.crc32(0x40, data).expect("crc2 cached");
        assert_eq!(c1, c2);
        assert_eq!(cache.total_hashed_bytes, data.len() * 2);

        // Distinct offsets past MAX_FIT_HASHED_BYTES are rejected.
        cache.total_hashed_bytes = MAX_FIT_HASHED_BYTES - 4;
        assert!(cache.sha256(0x80, b"12345").is_err());
        // Already-cached entry still succeeds without charging again.
        assert_eq!(cache.sha256(0x40, data).expect("still cached"), d1);
    }
}

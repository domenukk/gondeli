// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room Ghidra `.gdt` `ItemSerializer`, streaming ZIP, and DB4 `LocalBufferFile` reader.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Read as _;

use flate2::read::DeflateDecoder;

use crate::bps::crc32;
use crate::error::LoaderError;

const JAVA_STREAM_MAGIC: [u8; 4] = [0xac, 0xed, 0x00, 0x05];
const ITEM_SERIALIZER_MAGIC: u64 = 0x2e30_2126_34e9_2c20;
const ITEM_SERIALIZER_VERSION: u32 = 1;
const ZIP_LFH_MAGIC: [u8; 4] = [b'P', b'K', 0x03, 0x04];
const ZIP_DD_MAGIC: [u8; 4] = [b'P', b'K', 0x07, 0x08];
const DB4_HEADER_MAGIC: u64 = 0x2f30_312c_3429_2c2a;
const DB4_HEADER_VERSION: u32 = 1;
const DB4_BUF_PREFIX_LEN: usize = 5;
const MIN_DB4_BUFFER_SIZE: usize = 1024;
const MAX_DB4_BUFFER_SIZE: usize = 1_048_576;
const MAX_BTREE_DEPTH: usize = 64;
const MAX_BTREE_NODES: usize = 1_000_000;
const MAX_TABLE_ROWS: usize = 1_000_000;

const NODE_LONGKEY_INTERIOR: u8 = 0;
const NODE_LONGKEY_VAR_REC: u8 = 1;
const NODE_LONGKEY_FIXED_REC: u8 = 2;
const NODE_VARKEY_VAR_REC: u8 = 4;
const NODE_FIXEDKEY_VAR_REC: u8 = 6;
const NODE_DB_PARAMS: u8 = 9;

pub(crate) const FT_BYTE: u8 = 0;
pub(crate) const FT_SHORT: u8 = 1;
pub(crate) const FT_INT: u8 = 2;
pub(crate) const FT_LONG: u8 = 3;
pub(crate) const FT_STRING: u8 = 4;
pub(crate) const FT_BINARY: u8 = 5;
pub(crate) const FT_BOOL: u8 = 6;

/// Fast non-allocating check for the Ghidra `.gdt` `ItemSerializer` header signature.
pub(crate) fn has_gdt_magic(bytes: &[u8]) -> bool {
    if bytes.len() < 14 || bytes[..4] != JAVA_STREAM_MAGIC {
        return false;
    }
    let blk_start = match bytes[4] {
        0x77 => 6,
        0x7a => 9,
        _ => return false,
    };
    let Some(magic_slice) = bytes.get(blk_start..blk_start + 8) else {
        return false;
    };
    u64::from_be_bytes([
        magic_slice[0],
        magic_slice[1],
        magic_slice[2],
        magic_slice[3],
        magic_slice[4],
        magic_slice[5],
        magic_slice[6],
        magic_slice[7],
    ]) == ITEM_SERIALIZER_MAGIC
}

pub(crate) fn gdt_err(msg: impl Into<String>) -> LoaderError {
    LoaderError::TypeArchive(format!("GDT: {}", msg.into()))
}

pub(crate) struct UnpackedGdt {
    pub(crate) item_name: String,
    pub(crate) buffer_file: Vec<u8>,
}

pub(crate) fn unpack_gdt_container(
    bytes: &[u8],
    max_uncompressed: usize,
) -> Result<UnpackedGdt, LoaderError> {
    if bytes.len() < 18 || bytes[..4] != JAVA_STREAM_MAGIC {
        return Err(gdt_err("missing Java Object Serialization header"));
    }
    let (blk_len, blk_start) = match bytes[4] {
        0x77 => (usize::from(bytes[5]), 6usize),
        0x7a => {
            let len = read_u32_be(bytes, 5)? as usize;
            (len, 9usize)
        }
        other => {
            return Err(gdt_err(format!(
                "unexpected Java stream block tag 0x{other:02x}"
            )));
        }
    };
    let blk_end = blk_start
        .checked_add(blk_len)
        .ok_or_else(|| gdt_err("blockdata length overflow"))?;
    let blk = bytes
        .get(blk_start..blk_end)
        .ok_or_else(|| gdt_err("truncated ItemSerializer blockdata"))?;

    let mut cur = Cursor::new(blk);
    let magic = cur.read_u64_be()?;
    if magic != ITEM_SERIALIZER_MAGIC {
        return Err(gdt_err(format!(
            "invalid ItemSerializer magic 0x{magic:016x}"
        )));
    }
    let version = cur.read_u32_be()?;
    if version != ITEM_SERIALIZER_VERSION {
        return Err(gdt_err(format!(
            "unsupported ItemSerializer format version {version} (expected {ITEM_SERIALIZER_VERSION})"
        )));
    }
    let item_name = cur.read_java_utf()?;
    let _content_type = cur.read_java_utf()?;
    let _file_type = cur.read_u32_be()?;
    let expected_len = cur.read_u64_be()?;
    if expected_len == 0 {
        return Err(gdt_err("empty packed DB4 payload"));
    }
    if expected_len > max_uncompressed as u64 {
        return Err(gdt_err(format!(
            "declared uncompressed size {expected_len} exceeds limit {max_uncompressed}"
        )));
    }

    let zip_bytes = bytes
        .get(blk_end..)
        .ok_or_else(|| gdt_err("missing ZIP payload after header"))?;
    if zip_bytes.len() < 30 || zip_bytes[..4] != ZIP_LFH_MAGIC {
        return Err(gdt_err("missing ZIP local file header (PK\\x03\\x04)"));
    }
    let flags = read_u16_le(zip_bytes, 6)?;
    let method = read_u16_le(zip_bytes, 8)?;
    let hdr_crc = gndli_core::read_u32_le(zip_bytes, 14).ok_or_else(|| gdt_err("truncated u32"))?;
    let hdr_comp =
        gndli_core::read_u32_le(zip_bytes, 18).ok_or_else(|| gdt_err("truncated u32"))? as usize;
    let hdr_uncomp =
        u64::from(gndli_core::read_u32_le(zip_bytes, 22).ok_or_else(|| gdt_err("truncated u32"))?);
    let fn_len = usize::from(read_u16_le(zip_bytes, 26)?);
    let ex_len = usize::from(read_u16_le(zip_bytes, 28)?);
    let data_start = 30usize
        .checked_add(fn_len)
        .and_then(|v| v.checked_add(ex_len))
        .ok_or_else(|| gdt_err("ZIP local header length overflow"))?;
    let stream = zip_bytes
        .get(data_start..)
        .ok_or_else(|| gdt_err("truncated ZIP entry header"))?;

    let cap = max_uncompressed.min(expected_len as usize);
    let has_dd = (flags & 0x0008) != 0;
    let (out, consumed) = match method {
        0 => {
            if has_dd {
                return Err(gdt_err("stored ZIP entry cannot use data descriptor"));
            }
            if hdr_comp > cap {
                return Err(gdt_err("stored ZIP entry exceeds uncompressed size limit"));
            }
            let slice = stream
                .get(..hdr_comp)
                .ok_or_else(|| gdt_err("truncated stored ZIP entry"))?;
            (slice.to_vec(), hdr_comp)
        }
        8 => {
            let mut decoder = DeflateDecoder::new(stream);
            let mut buf = Vec::with_capacity(cap.min(1024 * 1024));
            let limit = (cap as u64).saturating_add(1);
            let mut limited = decoder.by_ref().take(limit);
            limited
                .read_to_end(&mut buf)
                .map_err(|err| gdt_err(format!("deflate decode failed: {err}")))?;
            if buf.len() > cap {
                return Err(gdt_err(format!("deflate output exceeds limit {cap} bytes")));
            }
            let used = usize::try_from(decoder.total_in())
                .map_err(|_err| gdt_err("deflate consumed-byte count overflow"))?;
            (buf, used)
        }
        other => {
            return Err(gdt_err(format!(
                "unsupported ZIP compression method {other} (expected 0 or 8)"
            )));
        }
    };

    let (expected_crc, expected_uncomp) = if has_dd {
        let dd = stream
            .get(consumed..)
            .ok_or_else(|| gdt_err("missing ZIP data descriptor"))?;
        if dd.len() >= 16 && dd[..4] == ZIP_DD_MAGIC {
            let crc = gndli_core::read_u32_le(dd, 4).ok_or_else(|| gdt_err("truncated u32"))?;
            let uncomp = gndli_core::read_u32_le(dd, 12).ok_or_else(|| gdt_err("truncated u32"))?;
            (crc, u64::from(uncomp))
        } else if dd.len() >= 12 {
            let crc = gndli_core::read_u32_le(dd, 0).ok_or_else(|| gdt_err("truncated u32"))?;
            let uncomp = gndli_core::read_u32_le(dd, 8).ok_or_else(|| gdt_err("truncated u32"))?;
            (crc, u64::from(uncomp))
        } else {
            return Err(gdt_err("truncated ZIP data descriptor"));
        }
    } else {
        (hdr_crc, hdr_uncomp)
    };

    if out.len() as u64 != expected_len || out.len() as u64 != expected_uncomp {
        return Err(gdt_err(format!(
            "uncompressed length mismatch: got {}, header={expected_len}, zip={expected_uncomp}",
            out.len()
        )));
    }
    let actual_crc = crc32(&out);
    if actual_crc != expected_crc {
        return Err(gdt_err(format!(
            "ZIP CRC-32 mismatch: got 0x{actual_crc:08x}, expected 0x{expected_crc:08x}"
        )));
    }

    Ok(UnpackedGdt {
        item_name,
        buffer_file: out,
    })
}

pub(crate) struct Db4File<'a> {
    data: &'a [u8],
    buffer_size: usize,
    buffer_count: usize,
}

impl<'a> Db4File<'a> {
    pub(crate) fn open(data: &'a [u8]) -> Result<Self, LoaderError> {
        if data.len() < MIN_DB4_BUFFER_SIZE {
            return Err(gdt_err("DB4 buffer file shorter than minimum header"));
        }
        let magic = read_u64_be(data, 0)?;
        if magic != DB4_HEADER_MAGIC {
            return Err(gdt_err(format!("invalid DB4 header magic 0x{magic:016x}")));
        }
        let version = read_u32_be(data, 16)?;
        if version != DB4_HEADER_VERSION {
            return Err(gdt_err(format!(
                "unsupported DB4 buffer file version {version} (expected {DB4_HEADER_VERSION})"
            )));
        }
        let buffer_size = read_u32_be(data, 20)? as usize;
        if !(MIN_DB4_BUFFER_SIZE..=MAX_DB4_BUFFER_SIZE).contains(&buffer_size)
            || !buffer_size.is_power_of_two()
        {
            return Err(gdt_err(format!("invalid DB4 buffer size {buffer_size}")));
        }
        let total_blocks = data.len() / buffer_size;
        if total_blocks < 3 {
            return Err(gdt_err("DB4 buffer file missing parameter or master block"));
        }
        Ok(Self {
            data,
            buffer_size,
            buffer_count: total_blocks - 1,
        })
    }

    fn buffer(&self, bid: i32) -> Result<&'a [u8], LoaderError> {
        if bid < 0 {
            return Err(gdt_err(format!("negative DB4 buffer id {bid}")));
        }
        let idx = bid as usize;
        if idx >= self.buffer_count {
            return Err(gdt_err(format!(
                "DB4 buffer id {bid} out of range (count={})",
                self.buffer_count
            )));
        }
        let start = (idx + 1)
            .checked_mul(self.buffer_size)
            .ok_or_else(|| gdt_err("DB4 buffer offset overflow"))?;
        let end = start
            .checked_add(self.buffer_size)
            .ok_or_else(|| gdt_err("DB4 buffer end overflow"))?;
        let raw = self
            .data
            .get(start..end)
            .ok_or_else(|| gdt_err("truncated DB4 buffer"))?;
        if raw[0] != 0 {
            return Err(gdt_err(format!(
                "referenced DB4 buffer {bid} is marked free"
            )));
        }
        let stored_id = read_u32_be(raw, 1)? as usize;
        if stored_id != idx {
            return Err(gdt_err(format!(
                "DB4 buffer id mismatch: slot {idx} stores id {stored_id}"
            )));
        }
        Ok(&raw[DB4_BUF_PREFIX_LEN..])
    }

    pub(crate) fn master_root_id(&self) -> Result<i32, LoaderError> {
        let b0 = self.buffer(0)?;
        if b0.len() < 10 || b0[0] != NODE_DB_PARAMS {
            return Err(gdt_err(format!(
                "unexpected DB4 parameter node type 0x{:02x}",
                b0.first().copied().unwrap_or(0xff)
            )));
        }
        read_i32_be(b0, 6)
    }

    pub(crate) fn scan_long_key_table(
        &self,
        root_id: i32,
        field_types: &[u8],
    ) -> Result<Vec<LongRow>, LoaderError> {
        if root_id < 0 {
            return Ok(Vec::new());
        }
        let mut cur_id = root_id;
        let mut depth = 0usize;
        let mut seen = BTreeSet::new();
        loop {
            if depth >= MAX_BTREE_DEPTH {
                return Err(gdt_err("DB4 B-tree interior depth exceeds limit"));
            }
            if !seen.insert(cur_id) {
                return Err(gdt_err("cycle detected in DB4 B-tree interior nodes"));
            }
            let buf = self.buffer(cur_id)?;
            let nt = *buf.first().ok_or_else(|| gdt_err("empty DB4 node"))?;
            if nt == NODE_LONGKEY_INTERIOR {
                if buf.len() < 17 {
                    return Err(gdt_err("truncated long-key interior node"));
                }
                let kc = read_i32_be(buf, 1)?;
                if kc < 0 {
                    return Err(gdt_err(format!("negative DB4 interior key count {kc}")));
                }
                if kc == 0 {
                    return Ok(Vec::new());
                }
                cur_id = read_i32_be(buf, 13)?;
                depth += 1;
            } else {
                break;
            }
        }

        let fixed_len = fixed_record_len(field_types);
        let mut rows = Vec::new();
        let mut leaf_seen = BTreeSet::new();
        while cur_id >= 0 {
            if leaf_seen.len() >= MAX_BTREE_NODES {
                return Err(gdt_err("DB4 leaf node traversal limit exceeded"));
            }
            if !leaf_seen.insert(cur_id) {
                return Err(gdt_err("cycle detected in DB4 leaf sibling chain"));
            }
            let buf = self.buffer(cur_id)?;
            if buf.len() < 13 {
                return Err(gdt_err("truncated long-key leaf node header"));
            }
            let nt = buf[0];
            let kc_raw = read_i32_be(buf, 1)?;
            let next_id = read_i32_be(buf, 9)?;
            if kc_raw < 0 {
                return Err(gdt_err("negative DB4 leaf key count"));
            }
            let kc = kc_raw as usize;
            match nt {
                NODE_LONGKEY_VAR_REC => {
                    let dir_end = 13usize
                        .checked_add(kc.checked_mul(13).ok_or_else(|| gdt_err("dir overflow"))?)
                        .ok_or_else(|| gdt_err("dir overflow"))?;
                    if dir_end > buf.len() {
                        return Err(gdt_err("long-key var-record directory exceeds buffer"));
                    }
                    let mut prev_end = buf.len();
                    for i in 0..kc {
                        if rows.len() >= MAX_TABLE_ROWS {
                            return Err(gdt_err("DB4 table row count exceeds safety limit"));
                        }
                        let base = 13 + i * 13;
                        let key = read_i64_be(buf, base)?;
                        let off_raw = read_i32_be(buf, base + 8)?;
                        let flags = buf[base + 12];
                        if flags != 0 {
                            return Err(gdt_err(format!(
                                "unsupported indirect/chained DB4 record (flags=0x{flags:02x})"
                            )));
                        }
                        if off_raw < 0 {
                            return Err(gdt_err("negative DB4 record offset"));
                        }
                        let off = off_raw as usize;
                        if off < dir_end || off > prev_end {
                            return Err(gdt_err("overlapping or out-of-bounds DB4 record offset"));
                        }
                        let fields = decode_fields(&buf[off..prev_end], field_types)?;
                        rows.push(LongRow { key, fields });
                        prev_end = off;
                    }
                }
                NODE_LONGKEY_FIXED_REC => {
                    let flen = fixed_len
                        .ok_or_else(|| gdt_err("fixed-record node used for variable schema"))?;
                    let stride = 8usize
                        .checked_add(flen)
                        .ok_or_else(|| gdt_err("fixed stride overflow"))?;
                    let total = 13usize
                        .checked_add(
                            kc.checked_mul(stride)
                                .ok_or_else(|| gdt_err("fixed node overflow"))?,
                        )
                        .ok_or_else(|| gdt_err("fixed node overflow"))?;
                    if total > buf.len() {
                        return Err(gdt_err("long-key fixed-record entries exceed buffer"));
                    }
                    for i in 0..kc {
                        if rows.len() >= MAX_TABLE_ROWS {
                            return Err(gdt_err("DB4 table row count exceeds safety limit"));
                        }
                        let base = 13 + i * stride;
                        let key = read_i64_be(buf, base)?;
                        let fields = decode_fields(&buf[base + 8..base + stride], field_types)?;
                        rows.push(LongRow { key, fields });
                    }
                }
                other => {
                    return Err(gdt_err(format!(
                        "unsupported long-key DB4 leaf node type {other}"
                    )));
                }
            }
            cur_id = next_id;
        }
        Ok(rows)
    }

    pub(crate) fn scan_string_kv_table(
        &self,
        root_id: i32,
    ) -> Result<BTreeMap<String, String>, LoaderError> {
        let mut out = BTreeMap::new();
        let mut cur_id = root_id;
        let mut seen = BTreeSet::new();
        let schema = [FT_STRING, FT_STRING];
        while cur_id >= 0 {
            if seen.len() >= MAX_BTREE_NODES || !seen.insert(cur_id) {
                return Err(gdt_err("cycle or limit exceeded in var-key leaf chain"));
            }
            let buf = self.buffer(cur_id)?;
            if buf.len() < 14 {
                return Err(gdt_err("truncated var-key leaf header"));
            }
            if buf[0] != NODE_VARKEY_VAR_REC {
                return Err(gdt_err(format!(
                    "unsupported var-key DB4 node type {} in DataTypeManager",
                    buf[0]
                )));
            }
            let kc_raw = read_i32_be(buf, 2)?;
            let next_id = read_i32_be(buf, 10)?;
            if kc_raw < 0 {
                return Err(gdt_err("negative var-key leaf count"));
            }
            let kc = kc_raw as usize;
            let dir_end = 14usize
                .checked_add(kc.checked_mul(5).ok_or_else(|| gdt_err("dir overflow"))?)
                .ok_or_else(|| gdt_err("dir overflow"))?;
            if dir_end > buf.len() {
                return Err(gdt_err("var-key directory exceeds buffer"));
            }
            let mut prev_end = buf.len();
            for i in 0..kc {
                let base = 14 + i * 5;
                let off_raw = read_i32_be(buf, base)?;
                let flags = buf[base + 4];
                if flags != 0 {
                    return Err(gdt_err("unsupported indirect record in DataTypeManager"));
                }
                if off_raw < 0 {
                    return Err(gdt_err("negative var-key record offset"));
                }
                let off = off_raw as usize;
                if off < dir_end || off > prev_end {
                    return Err(gdt_err("out-of-bounds var-key record offset"));
                }
                let vals = decode_fields(&buf[off..prev_end], &schema)?;
                let k = vals[0].as_str().unwrap_or_default().to_string();
                let v = vals[1].as_str().unwrap_or_default().to_string();
                let _prev = out.insert(k, v);
                prev_end = off;
            }
            cur_id = next_id;
        }
        Ok(out)
    }

    pub(crate) fn scan_byte_string_table(
        &self,
        root_id: i32,
    ) -> Result<BTreeMap<i8, String>, LoaderError> {
        let mut out = BTreeMap::new();
        let mut cur_id = root_id;
        let mut seen = BTreeSet::new();
        let schema = [FT_STRING];
        while cur_id >= 0 {
            if seen.len() >= MAX_BTREE_NODES || !seen.insert(cur_id) {
                return Err(gdt_err("cycle or limit exceeded in fixed-key leaf chain"));
            }
            let buf = self.buffer(cur_id)?;
            if buf.len() < 13 {
                return Err(gdt_err("truncated fixed-key leaf header"));
            }
            if buf[0] != NODE_FIXEDKEY_VAR_REC {
                return Err(gdt_err(format!(
                    "unsupported fixed-key DB4 node type {} in Calling Conventions",
                    buf[0]
                )));
            }
            let kc_raw = read_i32_be(buf, 1)?;
            let next_id = read_i32_be(buf, 9)?;
            if kc_raw < 0 {
                return Err(gdt_err("negative fixed-key leaf count"));
            }
            let kc = kc_raw as usize;
            let stride = 6usize;
            let dir_end = 13usize
                .checked_add(
                    kc.checked_mul(stride)
                        .ok_or_else(|| gdt_err("dir overflow"))?,
                )
                .ok_or_else(|| gdt_err("dir overflow"))?;
            if dir_end > buf.len() {
                return Err(gdt_err("fixed-key directory exceeds buffer"));
            }
            let mut prev_end = buf.len();
            for i in 0..kc {
                let base = 13 + i * stride;
                let key = buf[base] as i8;
                let off_raw = read_i32_be(buf, base + 1)?;
                let flags = buf[base + 5];
                if flags != 0 {
                    return Err(gdt_err(
                        "unsupported indirect record in Calling Conventions",
                    ));
                }
                if off_raw < 0 {
                    return Err(gdt_err("negative fixed-key record offset"));
                }
                let off = off_raw as usize;
                if off < dir_end || off > prev_end {
                    return Err(gdt_err("out-of-bounds fixed-key record offset"));
                }
                let vals = decode_fields(&buf[off..prev_end], &schema)?;
                if let Some(name) = vals[0].as_str() {
                    let _prev = out.insert(key, name.to_string());
                }
                prev_end = off;
            }
            cur_id = next_id;
        }
        Ok(out)
    }
}

pub(crate) struct TableSchema {
    pub(crate) version: i32,
    pub(crate) root_id: i32,
    pub(crate) key_type: u8,
    pub(crate) field_types: Vec<u8>,
}

pub(crate) struct LongRow {
    pub(crate) key: i64,
    pub(crate) fields: Vec<FieldVal>,
}

pub(crate) enum FieldVal {
    Byte(i8),
    Short(i16),
    Int(i32),
    Long(i64),
    Str(Option<String>),
    Bin(Option<Vec<u8>>),
    Bool(bool),
}

impl FieldVal {
    pub(crate) fn as_byte(&self) -> i8 {
        match *self {
            Self::Byte(v) => v,
            _ => 0,
        }
    }

    pub(crate) fn as_int(&self) -> i32 {
        match *self {
            Self::Int(v) => v,
            Self::Short(v) => i32::from(v),
            Self::Byte(v) => i32::from(v),
            _ => 0,
        }
    }

    pub(crate) fn as_long(&self) -> i64 {
        match *self {
            Self::Long(v) => v,
            Self::Int(v) => i64::from(v),
            _ => 0,
        }
    }

    pub(crate) fn as_bool(&self) -> bool {
        match *self {
            Self::Bool(v) => v,
            _ => false,
        }
    }

    pub(crate) fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(Some(s)) => Some(s.as_str()),
            _ => None,
        }
    }

    pub(crate) fn as_bin(&self) -> &[u8] {
        match self {
            Self::Bin(Some(b)) => b.as_slice(),
            _ => &[],
        }
    }
}

fn fixed_record_len(field_types: &[u8]) -> Option<usize> {
    let mut total = 0usize;
    for &t in field_types {
        let sz = match t {
            FT_BYTE | FT_BOOL => 1,
            FT_SHORT => 2,
            FT_INT => 4,
            FT_LONG => 8,
            _ => return None,
        };
        total = total.checked_add(sz)?;
    }
    Some(total)
}

fn decode_fields(slice: &[u8], field_types: &[u8]) -> Result<Vec<FieldVal>, LoaderError> {
    let mut cur = Cursor::new(slice);
    let mut out = Vec::with_capacity(field_types.len());
    for &ft in field_types {
        let val = match ft {
            FT_BYTE => FieldVal::Byte(cur.read_u8()? as i8),
            FT_SHORT => FieldVal::Short(cur.read_u16_be()? as i16),
            FT_INT => FieldVal::Int(cur.read_i32_be()?),
            FT_LONG => FieldVal::Long(cur.read_i64_be()?),
            FT_BOOL => FieldVal::Bool(cur.read_u8()? != 0),
            FT_STRING => {
                let len = cur.read_i32_be()?;
                if len < 0 {
                    FieldVal::Str(None)
                } else {
                    let raw = cur.read_bytes(len as usize)?;
                    let s = core::str::from_utf8(raw)
                        .map_err(|err| gdt_err(format!("non-UTF-8 DB4 string: {err}")))?;
                    FieldVal::Str(Some(s.to_string()))
                }
            }
            FT_BINARY => {
                let len = cur.read_i32_be()?;
                if len < 0 {
                    FieldVal::Bin(None)
                } else {
                    let raw = cur.read_bytes(len as usize)?;
                    FieldVal::Bin(Some(raw.to_vec()))
                }
            }
            other => {
                return Err(gdt_err(format!(
                    "unsupported DB4 column field type {other}"
                )));
            }
        };
        out.push(val);
    }
    Ok(out)
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], LoaderError> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| gdt_err("cursor overflow"))?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or_else(|| gdt_err("unexpected end of DB4 record"))?;
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, LoaderError> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16_be(&mut self) -> Result<u16, LoaderError> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_be_bytes([b[0], b[1]]))
    }

    fn read_u32_be(&mut self) -> Result<u32, LoaderError> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i32_be(&mut self) -> Result<i32, LoaderError> {
        Ok(self.read_u32_be()? as i32)
    }

    fn read_u64_be(&mut self) -> Result<u64, LoaderError> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_be_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_i64_be(&mut self) -> Result<i64, LoaderError> {
        Ok(self.read_u64_be()? as i64)
    }

    fn read_java_utf(&mut self) -> Result<String, LoaderError> {
        let len = usize::from(self.read_u16_be()?);
        let raw = self.read_bytes(len)?;
        let s = core::str::from_utf8(raw)
            .map_err(|err| gdt_err(format!("non-UTF-8 Java header string: {err}")))?;
        Ok(s.to_string())
    }
}

fn read_u16_le(data: &[u8], off: usize) -> Result<u16, LoaderError> {
    gndli_core::read_u16_le(data, off).ok_or_else(|| gdt_err("truncated u16"))
}

fn read_u32_be(data: &[u8], off: usize) -> Result<u32, LoaderError> {
    gndli_core::read_u32_be(data, off).ok_or_else(|| gdt_err("truncated u32"))
}

fn read_i32_be(data: &[u8], off: usize) -> Result<i32, LoaderError> {
    Ok(read_u32_be(data, off)? as i32)
}

fn read_u64_be(data: &[u8], off: usize) -> Result<u64, LoaderError> {
    gndli_core::read_u64_be(data, off).ok_or_else(|| gdt_err("truncated u64"))
}

fn read_i64_be(data: &[u8], off: usize) -> Result<i64, LoaderError> {
    Ok(read_u64_be(data, off)? as i64)
}

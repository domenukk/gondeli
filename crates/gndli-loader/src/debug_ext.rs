//! Clean-room DWARF v5 `.debug_macro` and Linux `BTF` (BPF Type Format) parsers.
//!
//! Strictly bounds-checked, `#![forbid(unsafe_code)]`, `wasm32-unknown-unknown`-clean, and
//! capped against oversized tables or strings.

use gndli_core::{
    Endianness, read_u16_be, read_u16_le, read_u32_be, read_u32_le, read_u64_be, read_u64_le,
};
use object::{File, Object, ObjectSection};
use serde::{Deserialize, Serialize};

use crate::detect::detect_format;
use crate::error::LoaderError;
use crate::recipe::BinaryFormat;

/// Linux BPF Type Format (BTF) header magic (`0xeb9f`, native endian).
pub const BTF_MAGIC: u16 = 0xeb9f;

const MAX_MACRO_UNITS: usize = 4_096;
const MAX_MACRO_ENTRIES: usize = 100_000;
const MAX_MACRO_STR_LEN: usize = 16_384;
const MAX_BTF_TYPES: usize = 200_000;
const MAX_BTF_MEMBERS_TOTAL: usize = 500_000;
const MAX_BTF_NAME_LEN: usize = 4_096;
const BTF_HEADER_MIN_LEN: usize = 24;

fn derr_fmt(format: BinaryFormat, reason: impl Into<String>) -> LoaderError {
    LoaderError::Parse {
        format,
        reason: reason.into(),
    }
}

fn derr(reason: impl Into<String>) -> LoaderError {
    derr_fmt(BinaryFormat::Elf, reason)
}

fn r16(b: &[u8], off: usize, e: Endianness) -> Result<u16, LoaderError> {
    match e {
        Endianness::Little => read_u16_le(b, off),
        Endianness::Big => read_u16_be(b, off),
    }
    .ok_or_else(|| derr("truncated u16"))
}

fn r32(b: &[u8], off: usize, e: Endianness) -> Result<u32, LoaderError> {
    match e {
        Endianness::Little => read_u32_le(b, off),
        Endianness::Big => read_u32_be(b, off),
    }
    .ok_or_else(|| derr("truncated u32"))
}

fn r64(b: &[u8], off: usize, e: Endianness) -> Result<u64, LoaderError> {
    match e {
        Endianness::Little => read_u64_le(b, off),
        Endianness::Big => read_u64_be(b, off),
    }
    .ok_or_else(|| derr("truncated u64"))
}

fn read_uleb128(data: &[u8], pos: &mut usize) -> Result<u64, LoaderError> {
    let mut result = 0u64;
    let mut shift = 0u32;
    for _ in 0..10 {
        let &byte = data
            .get(*pos)
            .ok_or_else(|| derr("truncated ULEB128 in .debug_macro"))?;
        *pos += 1;
        let low = u64::from(byte & 0x7f);
        if shift == 63 && low > 1 {
            return Err(derr("ULEB128 overflow in .debug_macro"));
        }
        result |= low << shift;
        if (byte & 0x80) == 0 {
            return Ok(result);
        }
        shift += 7;
    }
    Err(derr("ULEB128 exceeds 10 bytes in .debug_macro"))
}

fn read_cstr(
    data: &[u8],
    start: usize,
    max_len: usize,
    label: &str,
) -> Result<(String, usize), LoaderError> {
    if start >= data.len() {
        return Err(derr(format!("{label} offset {start:#x} out of bounds")));
    }
    let limit = start.saturating_add(max_len + 1).min(data.len());
    let slice = &data[start..limit];
    let nul = slice.iter().position(|&b| b == 0).ok_or_else(|| {
        derr(format!(
            "{label} missing NUL terminator or exceeds {max_len} bytes"
        ))
    })?;
    Ok((
        String::from_utf8_lossy(&slice[..nul]).into_owned(),
        start + nul + 1,
    ))
}

// ---------------------------------------------------------------------------
// 1. DWARF v5 `.debug_macro`
// ---------------------------------------------------------------------------

/// Parsed DWARF v5 `.debug_macro` unit header.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DebugMacroHeader {
    /// DWARF macro version (`5`).
    pub version: u16,
    /// Raw header flags byte (`0..=7`).
    pub flags: u8,
    /// `true` for 64-bit DWARF offsets (`flags & 1`).
    pub is_dwarf64: bool,
    /// Optional offset into `.debug_line` (`flags & 2`).
    pub debug_line_offset: Option<u64>,
    /// Number of custom opcode entries in the optional `opcode_operands_table` (`flags & 4`).
    pub custom_opcode_count: u8,
}

/// Decoded DWARF v5 macro entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DebugMacroEntry {
    /// `DW_MACRO_define` / `DW_MACRO_define_strp` (resolved text when `.debug_str` is provided).
    Define {
        /// Source line number (`0` for command-line/built-in defines).
        line: u64,
        /// Macro body (`"NAME value"` or `"NAME(a) body"`), or `None` if `.debug_str` absent.
        text: Option<String>,
        /// Optional `.debug_str` offset (when encoded as `define_strp`).
        str_offset: Option<u64>,
    },
    /// `DW_MACRO_undef` / `DW_MACRO_undef_strp`.
    Undef {
        /// Source line number.
        line: u64,
        /// Macro name, or `None` if `.debug_str` absent.
        text: Option<String>,
        /// Optional `.debug_str` offset.
        str_offset: Option<u64>,
    },
    /// `DW_MACRO_start_file`.
    StartFile {
        /// Line number of the `#include` directive.
        line: u64,
        /// Line-table file index.
        file_index: u64,
    },
    /// `DW_MACRO_end_file`.
    EndFile,
    /// `DW_MACRO_import` referencing another macro unit offset inside `.debug_macro`.
    Import {
        /// Offset within `.debug_macro`.
        unit_offset: u64,
    },
    /// `DW_MACRO_define_sup` referencing a supplementary object file `.debug_str`.
    DefineSup {
        /// Source line number.
        line: u64,
        /// Offset within the supplementary `.debug_str`.
        sup_offset: u64,
    },
    /// `DW_MACRO_undef_sup` referencing a supplementary object file `.debug_str`.
    UndefSup {
        /// Source line number.
        line: u64,
        /// Offset within the supplementary `.debug_str`.
        sup_offset: u64,
    },
    /// `DW_MACRO_import_sup` referencing a macro unit inside a supplementary object file.
    ImportSup {
        /// Offset within the supplementary `.debug_macro`.
        sup_offset: u64,
    },
    /// `DW_MACRO_define_strx` (indexed string table entry).
    DefineStrx {
        /// Source line number.
        line: u64,
        /// Index into `.debug_str_offsets`.
        strx_index: u64,
    },
    /// `DW_MACRO_undef_strx` (indexed string table entry).
    UndefStrx {
        /// Source line number.
        line: u64,
        /// Index into `.debug_str_offsets`.
        strx_index: u64,
    },
}

/// Single parsed DWARF v5 `.debug_macro` unit.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DebugMacroUnit {
    /// Starting byte offset of this unit inside `.debug_macro`.
    pub offset: usize,
    /// Parsed header.
    pub header: DebugMacroHeader,
    /// Ordered macro entries prior to the terminating `0x00` opcode.
    pub entries: Vec<DebugMacroEntry>,
}

fn read_dwarf_off(
    data: &[u8],
    pos: &mut usize,
    is_64: bool,
    endian: Endianness,
) -> Result<u64, LoaderError> {
    if is_64 {
        let v = r64(data, *pos, endian)?;
        *pos += 8;
        Ok(v)
    } else {
        let v = u64::from(r32(data, *pos, endian)?);
        *pos += 4;
        Ok(v)
    }
}

/// Parse all DWARF v5 macro units stored in a `.debug_macro` section buffer.
pub fn parse_debug_macro(
    data: &[u8],
    debug_str: Option<&[u8]>,
    endian: Endianness,
) -> Result<Vec<DebugMacroUnit>, LoaderError> {
    let mut pos = 0usize;
    let mut units = Vec::new();
    let mut total_entries = 0usize;

    while pos < data.len() {
        if units.len() >= MAX_MACRO_UNITS {
            return Err(derr(".debug_macro unit count exceeds limit"));
        }
        let unit_start = pos;
        let version = r16(data, pos, endian)?;
        pos += 2;
        if version != 5 {
            return Err(derr(format!(
                "unsupported .debug_macro version {version} (expected 5)"
            )));
        }
        let &flags = data
            .get(pos)
            .ok_or_else(|| derr("truncated .debug_macro flags byte"))?;
        pos += 1;
        if (flags & !0x07) != 0 {
            return Err(derr(format!("unsupported .debug_macro flags {flags:#04x}")));
        }
        let is_dwarf64 = (flags & 0x01) != 0;
        let debug_line_offset = if (flags & 0x02) != 0 {
            Some(read_dwarf_off(data, &mut pos, is_dwarf64, endian)?)
        } else {
            None
        };
        let mut custom_opcode_count = 0u8;
        if (flags & 0x04) != 0 {
            custom_opcode_count = *data
                .get(pos)
                .ok_or_else(|| derr("truncated .debug_macro opcode_operands_table count"))?;
            pos += 1;
            for _ in 0..custom_opcode_count {
                let _op = *data
                    .get(pos)
                    .ok_or_else(|| derr("truncated .debug_macro custom opcode"))?;
                pos += 1;
                let op_count = read_uleb128(data, &mut pos)?;
                let op_count_u = usize::try_from(op_count)
                    .map_err(|_err| derr(".debug_macro custom operand count overflow"))?;
                let next = pos
                    .checked_add(op_count_u)
                    .filter(|&e| e <= data.len())
                    .ok_or_else(|| derr("truncated .debug_macro custom operand forms"))?;
                pos = next;
            }
        }
        let header = DebugMacroHeader {
            version,
            flags,
            is_dwarf64,
            debug_line_offset,
            custom_opcode_count,
        };

        let mut entries = Vec::new();
        let mut terminated = false;
        while pos < data.len() {
            let op = data[pos];
            pos += 1;
            if op == 0 {
                terminated = true;
                break;
            }
            total_entries += 1;
            if total_entries > MAX_MACRO_ENTRIES {
                return Err(derr(".debug_macro entry count exceeds limit"));
            }
            let entry = match op {
                0x01 | 0x02 => {
                    let line = read_uleb128(data, &mut pos)?;
                    let (text, after) =
                        read_cstr(data, pos, MAX_MACRO_STR_LEN, ".debug_macro string")?;
                    pos = after;
                    if op == 0x01 {
                        DebugMacroEntry::Define {
                            line,
                            text: Some(text),
                            str_offset: None,
                        }
                    } else {
                        DebugMacroEntry::Undef {
                            line,
                            text: Some(text),
                            str_offset: None,
                        }
                    }
                }
                0x03 => {
                    let line = read_uleb128(data, &mut pos)?;
                    let file_index = read_uleb128(data, &mut pos)?;
                    DebugMacroEntry::StartFile { line, file_index }
                }
                0x04 => DebugMacroEntry::EndFile,
                0x05 | 0x06 => {
                    let line = read_uleb128(data, &mut pos)?;
                    let off = read_dwarf_off(data, &mut pos, is_dwarf64, endian)?;
                    let text = if let Some(strs) = debug_str {
                        let off_u = usize::try_from(off)
                            .map_err(|_err| derr(".debug_str offset exceeds usize"))?;
                        let (s, _after) = read_cstr(strs, off_u, MAX_MACRO_STR_LEN, ".debug_str")?;
                        Some(s)
                    } else {
                        None
                    };
                    if op == 0x05 {
                        DebugMacroEntry::Define {
                            line,
                            text,
                            str_offset: Some(off),
                        }
                    } else {
                        DebugMacroEntry::Undef {
                            line,
                            text,
                            str_offset: Some(off),
                        }
                    }
                }
                0x07 => {
                    let unit_offset = read_dwarf_off(data, &mut pos, is_dwarf64, endian)?;
                    DebugMacroEntry::Import { unit_offset }
                }
                0x08 | 0x09 => {
                    let line = read_uleb128(data, &mut pos)?;
                    let sup_offset = read_dwarf_off(data, &mut pos, is_dwarf64, endian)?;
                    if op == 0x08 {
                        DebugMacroEntry::DefineSup { line, sup_offset }
                    } else {
                        DebugMacroEntry::UndefSup { line, sup_offset }
                    }
                }
                0x0a => {
                    let sup_offset = read_dwarf_off(data, &mut pos, is_dwarf64, endian)?;
                    DebugMacroEntry::ImportSup { sup_offset }
                }
                0x0b | 0x0c => {
                    let line = read_uleb128(data, &mut pos)?;
                    let strx_index = read_uleb128(data, &mut pos)?;
                    if op == 0x0b {
                        DebugMacroEntry::DefineStrx { line, strx_index }
                    } else {
                        DebugMacroEntry::UndefStrx { line, strx_index }
                    }
                }
                other => {
                    return Err(derr(format!(
                        "unsupported .debug_macro opcode {other:#04x}"
                    )));
                }
            };
            entries.push(entry);
        }
        if !terminated {
            return Err(derr(".debug_macro unit missing terminating 0x00 opcode"));
        }
        units.push(DebugMacroUnit {
            offset: unit_start,
            header,
            entries,
        });
    }
    Ok(units)
}

/// Extract and parse `.debug_macro` units (resolving `.debug_str` when present) from a binary.
///
/// Uses `uncompressed_data()` when available (compressed debug sections fail cleanly unless the
/// `object` crate's `compression` feature is enabled). Custom vendor opcodes declared in
/// `opcode_operands_table` are not interpreted and fail closed if encountered in the unit body.
pub fn extract_debug_macro_from_bytes(
    file_bytes: &[u8],
) -> Result<Vec<DebugMacroUnit>, LoaderError> {
    let fmt = detect_format(file_bytes);
    let file =
        File::parse(file_bytes).map_err(|err| derr_fmt(fmt, format!("container parse: {err}")))?;
    let endian = if file.is_little_endian() {
        Endianness::Little
    } else {
        Endianness::Big
    };
    let Some(macro_sec) = file.section_by_name(".debug_macro") else {
        return Ok(Vec::new());
    };
    let macro_data = macro_sec
        .uncompressed_data()
        .map_err(|err| derr_fmt(fmt, format!("read .debug_macro: {err}")))?;
    let debug_str = match file.section_by_name(".debug_str") {
        Some(sec) => Some(
            sec.uncompressed_data()
                .map_err(|err| derr_fmt(fmt, format!("read .debug_str: {err}")))?,
        ),
        None => None,
    };
    parse_debug_macro(&macro_data, debug_str.as_deref(), endian)
}

// ---------------------------------------------------------------------------
// 2. Linux `BTF` (BPF Type Format)
// ---------------------------------------------------------------------------

/// Parsed 24-byte Linux BTF header.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BtfHeader {
    /// Detected endianness (`BTF_MAGIC` `0xeb9f`).
    pub endian: Endianness,
    /// Format version (`1`).
    pub version: u8,
    /// Header flags (`0`).
    pub flags: u8,
    /// Total header length in bytes (`>= 24`).
    pub hdr_len: u32,
    /// Offset of the type section relative to `hdr_len`.
    pub type_off: u32,
    /// Byte length of the type section.
    pub type_len: u32,
    /// Offset of the string section relative to `hdr_len`.
    pub str_off: u32,
    /// Byte length of the string section.
    pub str_len: u32,
}

/// Standard Linux `BTF_KIND_*` discriminant (`1..=19`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum BtfKind {
    /// `BTF_KIND_INT` (1).
    Int = 1,
    /// `BTF_KIND_PTR` (2).
    Ptr = 2,
    /// `BTF_KIND_ARRAY` (3).
    Array = 3,
    /// `BTF_KIND_STRUCT` (4).
    Struct = 4,
    /// `BTF_KIND_UNION` (5).
    Union = 5,
    /// `BTF_KIND_ENUM` (6).
    Enum = 6,
    /// `BTF_KIND_FWD` (7).
    Fwd = 7,
    /// `BTF_KIND_TYPEDEF` (8).
    Typedef = 8,
    /// `BTF_KIND_VOLATILE` (9).
    Volatile = 9,
    /// `BTF_KIND_CONST` (10).
    Const = 10,
    /// `BTF_KIND_RESTRICT` (11).
    Restrict = 11,
    /// `BTF_KIND_FUNC` (12).
    Func = 12,
    /// `BTF_KIND_FUNC_PROTO` (13).
    FuncProto = 13,
    /// `BTF_KIND_VAR` (14).
    Var = 14,
    /// `BTF_KIND_DATASEC` (15).
    DataSec = 15,
    /// `BTF_KIND_FLOAT` (16).
    Float = 16,
    /// `BTF_KIND_DECL_TAG` (17).
    DeclTag = 17,
    /// `BTF_KIND_TYPE_TAG` (18).
    TypeTag = 18,
    /// `BTF_KIND_ENUM64` (19).
    Enum64 = 19,
}

impl BtfKind {
    fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::Int),
            2 => Some(Self::Ptr),
            3 => Some(Self::Array),
            4 => Some(Self::Struct),
            5 => Some(Self::Union),
            6 => Some(Self::Enum),
            7 => Some(Self::Fwd),
            8 => Some(Self::Typedef),
            9 => Some(Self::Volatile),
            10 => Some(Self::Const),
            11 => Some(Self::Restrict),
            12 => Some(Self::Func),
            13 => Some(Self::FuncProto),
            14 => Some(Self::Var),
            15 => Some(Self::DataSec),
            16 => Some(Self::Float),
            17 => Some(Self::DeclTag),
            18 => Some(Self::TypeTag),
            19 => Some(Self::Enum64),
            _ => None,
        }
    }

    fn trailing_bytes(self, vlen: usize) -> Option<usize> {
        match self {
            Self::Ptr
            | Self::Fwd
            | Self::Typedef
            | Self::Volatile
            | Self::Const
            | Self::Restrict
            | Self::Func
            | Self::Float
            | Self::TypeTag => Some(0),
            Self::Int | Self::Var | Self::DeclTag => Some(4),
            Self::Array => Some(12),
            Self::Enum | Self::FuncProto => vlen.checked_mul(8),
            Self::Struct | Self::Union | Self::DataSec | Self::Enum64 => vlen.checked_mul(12),
        }
    }
}

/// Member field parsed from a `BTF_KIND_STRUCT` or `BTF_KIND_UNION`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BtfMember {
    /// Member name (empty if anonymous).
    pub name: String,
    /// Referenced BTF type ID (1-based; `0` is `void`).
    pub type_id: u32,
    /// Bit offset from start of enclosing aggregate (masked to low 24 bits when `kflag == true`).
    pub bit_offset: u32,
    /// Bitfield width in bits (non-zero when `kflag == true` encodes a bitfield).
    pub bitfield_size: u8,
}

/// Single 1-based type record inside a [`BtfImage`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BtfType {
    /// 1-based BTF type identifier (`0` is implicitly `void`).
    pub id: u32,
    /// Resolved name from the BTF string section (empty for anonymous types).
    pub name: String,
    /// Type kind.
    pub kind: BtfKind,
    /// Raw `vlen` field (`info & 0xffff`).
    pub vlen: u16,
    /// `kflag` bit (`info >> 31`).
    pub kflag: bool,
    /// `size` (for sized types) or `type` (target BTF type ID).
    pub size_or_type: u32,
    /// Members for `Struct` / `Union` kinds (empty otherwise).
    pub members: Vec<BtfMember>,
}

/// Parsed Linux BTF image.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BtfImage {
    /// Validated BTF header.
    pub header: BtfHeader,
    /// Ordered 1-based BTF type entries.
    pub types: Vec<BtfType>,
}

/// Parse a raw Linux `.BTF` blob (auto-detecting LE vs BE from `BTF_MAGIC`).
pub fn parse_btf(data: &[u8]) -> Result<BtfImage, LoaderError> {
    if data.len() < BTF_HEADER_MIN_LEN {
        return Err(derr("BTF truncated before 24-byte header"));
    }
    let le_m = read_u16_le(data, 0).unwrap_or(0);
    let be_m = read_u16_be(data, 0).unwrap_or(0);
    let endian = if le_m == BTF_MAGIC {
        Endianness::Little
    } else if be_m == BTF_MAGIC {
        Endianness::Big
    } else {
        return Err(derr(format!(
            "invalid BTF magic {le_m:#06x} (expected {BTF_MAGIC:#06x})"
        )));
    };
    let version = data[2];
    let flags = data[3];
    if version != 1 || flags != 0 {
        return Err(derr(format!(
            "unsupported BTF version={version} flags={flags}"
        )));
    }
    let hdr_len = r32(data, 4, endian)?;
    let type_off = r32(data, 8, endian)?;
    let type_len = r32(data, 12, endian)?;
    let str_off = r32(data, 16, endian)?;
    let str_len = r32(data, 20, endian)?;
    if (hdr_len as usize) < BTF_HEADER_MIN_LEN || (hdr_len as usize) > data.len() {
        return Err(derr("BTF hdr_len out of bounds"));
    }
    if !type_off.is_multiple_of(4) {
        return Err(derr("BTF type_off is not 4-byte aligned"));
    }
    let hl = hdr_len as usize;
    let t_start = hl
        .checked_add(type_off as usize)
        .ok_or_else(|| derr("BTF type_off overflow"))?;
    let t_end = t_start
        .checked_add(type_len as usize)
        .filter(|&e| e <= data.len())
        .ok_or_else(|| derr("BTF type section out of bounds"))?;
    let s_start = hl
        .checked_add(str_off as usize)
        .ok_or_else(|| derr("BTF str_off overflow"))?;
    let s_end = s_start
        .checked_add(str_len as usize)
        .filter(|&e| e <= data.len())
        .ok_or_else(|| derr("BTF string section out of bounds"))?;
    let strings = &data[s_start..s_end];
    if !strings.is_empty() && strings[0] != 0 {
        return Err(derr("BTF string section must begin with a NUL byte"));
    }

    let mut types = Vec::new();
    let mut pos = t_start;
    let mut next_id = 1u32;
    let mut total_members = 0usize;
    while pos < t_end {
        if types.len() >= MAX_BTF_TYPES {
            return Err(derr("BTF type count exceeds limit"));
        }
        if pos.checked_add(12).is_none_or(|e| e > t_end) {
            return Err(derr("truncated btf_type header"));
        }
        let name_off = r32(data, pos, endian)? as usize;
        let info = r32(data, pos + 4, endian)?;
        let size_or_type = r32(data, pos + 8, endian)?;
        pos += 12;

        if (info & 0x60ff_0000) != 0 {
            return Err(derr(format!(
                "BTF type {next_id} has non-zero reserved info bits ({info:#010x})"
            )));
        }

        let vlen = (info & 0xffff) as u16;
        let kind_raw = ((info >> 24) & 0x1f) as u8;
        let kflag = (info >> 31) != 0;
        let kind = BtfKind::from_u8(kind_raw)
            .ok_or_else(|| derr(format!("unknown BTF kind {kind_raw}")))?;
        let trail = kind
            .trailing_bytes(usize::from(vlen))
            .ok_or_else(|| derr("BTF trailing payload overflow"))?;
        let trail_end = pos
            .checked_add(trail)
            .filter(|&e| e <= t_end)
            .ok_or_else(|| derr("truncated BTF trailing type data"))?;

        let name = if name_off == 0 && strings.is_empty() {
            String::new()
        } else {
            let (s, _after) = read_cstr(strings, name_off, MAX_BTF_NAME_LEN, "BTF string")?;
            s
        };

        let mut members = Vec::new();
        if matches!(kind, BtfKind::Struct | BtfKind::Union) {
            total_members = total_members.saturating_add(usize::from(vlen));
            if total_members > MAX_BTF_MEMBERS_TOTAL {
                return Err(derr("BTF total member count exceeds limit"));
            }
            members.reserve(usize::from(vlen).min(1024));
            for mi in 0..usize::from(vlen) {
                let mb = pos + mi * 12;
                let m_name_off = r32(data, mb, endian)? as usize;
                let m_type = r32(data, mb + 4, endian)?;
                let m_off = r32(data, mb + 8, endian)?;
                let m_name = if m_name_off == 0 && strings.is_empty() {
                    String::new()
                } else {
                    let (s, _after) =
                        read_cstr(strings, m_name_off, MAX_BTF_NAME_LEN, "BTF member")?;
                    s
                };
                let (bit_offset, bitfield_size) = if kflag {
                    (m_off & 0x00ff_ffff, (m_off >> 24) as u8)
                } else {
                    (m_off, 0)
                };
                members.push(BtfMember {
                    name: m_name,
                    type_id: m_type,
                    bit_offset,
                    bitfield_size,
                });
            }
        }
        pos = trail_end;
        types.push(BtfType {
            id: next_id,
            name,
            kind,
            vlen,
            kflag,
            size_or_type,
            members,
        });
        next_id = next_id
            .checked_add(1)
            .ok_or_else(|| derr("BTF type ID overflow"))?;
    }

    Ok(BtfImage {
        header: BtfHeader {
            endian,
            version,
            flags,
            hdr_len,
            type_off,
            type_len,
            str_off,
            str_len,
        },
        types,
    })
}

/// Combined optional extended debug metadata extracted by [`extract_debug_metadata`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExtendedDebugMetadata {
    /// Parsed DWARF v5 `.debug_macro` units (empty when absent).
    pub macro_units: Vec<DebugMacroUnit>,
    /// Parsed Linux `.BTF` section image (`None` when absent).
    pub btf: Option<BtfImage>,
}

/// Extract any optional DWARF v5 `.debug_macro` units and `.BTF` image from `file_bytes`.
pub fn extract_debug_metadata(file_bytes: &[u8]) -> Result<ExtendedDebugMetadata, LoaderError> {
    let macro_units = extract_debug_macro_from_bytes(file_bytes)?;
    let btf = extract_btf_from_bytes(file_bytes)?;
    Ok(ExtendedDebugMetadata { macro_units, btf })
}
/// Extract and parse a `.BTF` section from an object binary (returning `Ok(None)` if absent).
pub fn extract_btf_from_bytes(file_bytes: &[u8]) -> Result<Option<BtfImage>, LoaderError> {
    let fmt = detect_format(file_bytes);
    let file =
        File::parse(file_bytes).map_err(|err| derr_fmt(fmt, format!("container parse: {err}")))?;
    let Some(sec) = file.section_by_name(".BTF") else {
        return Ok(None);
    };
    let data = sec
        .uncompressed_data()
        .map_err(|err| derr_fmt(fmt, format!("read .BTF: {err}")))?;
    parse_btf(&data).map(Some)
}

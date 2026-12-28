//! Clean-room polyglot runtime container parsers: React Native Hermes `.hbc`, Flutter Dart AOT
//! snapshots, Unity `IL2CPP` `global-metadata.dat`, Electron `asar`, and Python `.pyc`.

use core::fmt::Write as _;
use std::collections::BTreeMap;

use serde::{Deserialize, Deserializer, Serialize};

use crate::error::LoaderError;
use crate::polyglot::{
    MAX_POLYGLOT_DEPTH, MAX_POLYGLOT_ENTRIES, RuntimeEngine, RuntimeInspection, RuntimeKind,
    RuntimeSymbol, charge_bytes, check_size_cap, parse_err, rd_u16_le, rd_u32_be, rd_u32_le,
    rd_u64_be, rd_u64_le,
};

const HERMES_MAGIC: u64 = 0xc61f_bc03_c103_191f;
/// Dart VM `Snapshot::kMagicValue` (`0xdcdc_f5f5`; LE wire bytes `[0xf5, 0xf5, 0xdc, 0xdc]`).
const DART_SNAPSHOT_MAGIC_LE: u32 = 0xdcdc_f5f5;
const IL2CPP_MAGIC: u32 = 0xfab1_1baf;
const MAX_MARSHAL_OBJECTS: usize = 262_144;
const MAX_ASAR_NODES: usize = MAX_POLYGLOT_ENTRIES * 2;

/// Maximum Electron `asar` JSON header byte length (`16 MiB`).
pub const MAX_ASAR_HEADER_BYTES: usize = 16 * 1024 * 1024;

/// Parsed React Native Hermes `.hbc` header summary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HermesHbcInfo {
    /// Bytecode format version (e.g. `74..=96`).
    pub version: u32,
    /// Lowercase hex 20-byte source SHA-1 hash from the header.
    pub source_hash_hex: String,
    /// Declared file length in bytes.
    pub file_length: u32,
    /// Global code function index.
    pub global_code_index: u32,
    /// Declared function count.
    pub function_count: u32,
    /// Declared string-kind count.
    pub string_kind_count: u32,
    /// Declared identifier count.
    pub identifier_count: u32,
    /// Declared string count.
    pub string_count: u32,
    /// Declared overflow string count.
    pub overflow_string_count: u32,
    /// Declared string storage byte size.
    pub string_storage_size: u32,
}

/// Parse a React Native Hermes `.hbc` bytecode header (128-byte fixed prefix; header-only counts
/// and sizes — function/string tables are not decoded).
pub fn parse_hermes_hbc(bytes: &[u8]) -> Result<HermesHbcInfo, LoaderError> {
    check_size_cap(bytes.len(), "hermes-hbc")?;
    if bytes.len() < 128 || rd_u64_le(bytes, 0)? != HERMES_MAGIC {
        return Err(parse_err("invalid Hermes .hbc magic or truncated header"));
    }
    let version = rd_u32_le(bytes, 8)?;
    let mut hash_hex = String::with_capacity(40);
    for &b in &bytes[12..32] {
        let _w = write!(hash_hex, "{b:02x}");
    }
    let file_length = rd_u32_le(bytes, 32)?;
    if (file_length as usize) > bytes.len() || file_length < 128 {
        return Err(parse_err("invalid Hermes .hbc file_length"));
    }
    Ok(HermesHbcInfo {
        version,
        source_hash_hex: hash_hex,
        file_length,
        global_code_index: rd_u32_le(bytes, 36)?,
        function_count: rd_u32_le(bytes, 40)?,
        string_kind_count: rd_u32_le(bytes, 44)?,
        identifier_count: rd_u32_le(bytes, 48)?,
        string_count: rd_u32_le(bytes, 52)?,
        overflow_string_count: rd_u32_le(bytes, 56)?,
        string_storage_size: rd_u32_le(bytes, 60)?,
    })
}

/// Dart VM snapshot kind discriminant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DartSnapshotKind {
    /// Full isolate snapshot (`0`).
    Full,
    /// Full core snapshot (`1`).
    FullCore,
    /// Full JIT snapshot (`2`).
    FullJit,
    /// Full AOT snapshot (`3`).
    FullAot,
    /// Module snapshot (`4`).
    Module,
    /// Empty / none (`5`).
    None,
    /// Unknown numeric kind.
    Unknown(u64),
}

/// Parsed Flutter / Dart AOT snapshot header.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DartAotInfo {
    /// Declared snapshot size (excluding 20-byte magic/size/kind prefix).
    pub size: u64,
    /// Snapshot kind.
    pub kind: DartSnapshotKind,
    /// 32-byte ASCII hex version hash.
    pub version_hash: String,
    /// Space-separated feature flags string.
    pub features: String,
}

/// Parse a Flutter / Dart VM snapshot header.
pub fn parse_dart_aot(bytes: &[u8]) -> Result<DartAotInfo, LoaderError> {
    check_size_cap(bytes.len(), "dart-aot")?;
    if bytes.len() < 52 {
        return Err(parse_err("truncated Dart snapshot header"));
    }
    let magic = rd_u32_le(bytes, 0)?;
    let magic_be = rd_u32_be(bytes, 0)?;
    if magic != DART_SNAPSHOT_MAGIC_LE && magic_be != DART_SNAPSHOT_MAGIC_LE {
        return Err(parse_err("invalid Dart snapshot magic"));
    }
    let is_be = magic_be == DART_SNAPSHOT_MAGIC_LE && magic != DART_SNAPSHOT_MAGIC_LE;
    let size = if is_be {
        rd_u64_be(bytes, 4)?
    } else {
        rd_u64_le(bytes, 4)?
    };
    let kind_raw = if is_be {
        rd_u64_be(bytes, 12)?
    } else {
        rd_u64_le(bytes, 12)?
    };
    let kind = match kind_raw {
        0 => DartSnapshotKind::Full,
        1 => DartSnapshotKind::FullCore,
        2 => DartSnapshotKind::FullJit,
        3 => DartSnapshotKind::FullAot,
        4 => DartSnapshotKind::Module,
        5 => DartSnapshotKind::None,
        other => DartSnapshotKind::Unknown(other),
    };
    let ver_bytes = &bytes[20..52];
    if !ver_bytes.iter().all(u8::is_ascii_graphic) {
        return Err(parse_err("invalid Dart snapshot version hash"));
    }
    let version_hash = String::from_utf8_lossy(ver_bytes).into_owned();
    let feat_limit = bytes.len().min(52 + 4096);
    let features = if let Some(nul) = bytes[52..feat_limit].iter().position(|&b| b == 0) {
        String::from_utf8_lossy(&bytes[52..52 + nul]).into_owned()
    } else {
        return Err(parse_err("unterminated Dart snapshot features string"));
    };
    Ok(DartAotInfo {
        size,
        kind,
        version_hash,
        features,
    })
}

/// Parsed Unity `IL2CPP` `global-metadata.dat` summary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Il2CppInfo {
    /// Metadata format version (`16..=35`).
    pub version: u32,
    /// `stringLiteral` table byte size.
    pub string_literal_size: u32,
    /// `string` table byte size.
    pub string_size: u32,
    /// `methods` table byte size.
    pub methods_size: u32,
    /// `typeDefinitions` table byte size.
    pub type_definitions_size: u32,
    /// NUL-terminated identifier strings decoded from `string` table (capped).
    pub strings: Vec<String>,
}

/// Parse a Unity `IL2CPP` `global-metadata.dat` header (table counts/sizes only for literals,
/// methods, and type definitions) and bounded identifier `string` table.
pub fn parse_il2cpp(bytes: &[u8]) -> Result<Il2CppInfo, LoaderError> {
    check_size_cap(bytes.len(), "il2cpp-metadata")?;
    if bytes.len() < 168 || rd_u32_le(bytes, 0)? != IL2CPP_MAGIC {
        return Err(parse_err(
            "invalid IL2CPP global-metadata magic or truncated header",
        ));
    }
    let version = rd_u32_le(bytes, 4)?;
    if !(16..=35).contains(&version) {
        return Err(parse_err(format!(
            "unsupported IL2CPP metadata version {version}"
        )));
    }
    let string_literal_off = rd_u32_le(bytes, 8)? as usize;
    let string_literal_size = rd_u32_le(bytes, 12)?;
    let string_off = rd_u32_le(bytes, 24)? as usize;
    let string_size = rd_u32_le(bytes, 28)?;
    let methods_off = rd_u32_le(bytes, 48)? as usize;
    let methods_size = rd_u32_le(bytes, 52)?;
    let typedef_off = rd_u32_le(bytes, 160)? as usize;
    let type_definitions_size = rd_u32_le(bytes, 164)?;
    if string_literal_off
        .checked_add(string_literal_size as usize)
        .is_none_or(|e| e > bytes.len())
    {
        return Err(parse_err("IL2CPP stringLiteral table out of bounds"));
    }
    let string_end = string_off
        .checked_add(string_size as usize)
        .filter(|&e| e <= bytes.len())
        .ok_or_else(|| parse_err("IL2CPP string table out of bounds"))?;
    if methods_off
        .checked_add(methods_size as usize)
        .is_none_or(|e| e > bytes.len())
    {
        return Err(parse_err("IL2CPP methods table out of bounds"));
    }
    if typedef_off
        .checked_add(type_definitions_size as usize)
        .is_none_or(|e| e > bytes.len())
    {
        return Err(parse_err("IL2CPP typeDefinitions table out of bounds"));
    }
    let mut strings = Vec::new();
    let mut str_budget = 0usize;
    for part in bytes[string_off..string_end].split(|&b| b == 0) {
        if strings.len() >= MAX_POLYGLOT_ENTRIES {
            break;
        }
        if !part.is_empty() {
            charge_bytes(&mut str_budget, part.len(), "IL2CPP strings")?;
            strings.push(String::from_utf8_lossy(part).into_owned());
        }
    }
    Ok(Il2CppInfo {
        version,
        string_literal_size,
        string_size,
        methods_size,
        type_definitions_size,
        strings,
    })
}

/// Single file entry inside an Electron `asar` archive.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct AsarEntry {
    /// Clean slash-separated archive-relative path.
    pub path: String,
    /// Byte offset relative to the start of the `asar` payload (when packed).
    pub offset: Option<u64>,
    /// File size in bytes.
    pub size: u64,
    /// `true` when marked `"unpacked": true`.
    pub unpacked: bool,
}

/// Parsed Electron `asar` archive header.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsarInfo {
    /// Header JSON byte length.
    pub header_json_len: u32,
    /// Byte offset where the packed file payload begins.
    pub data_offset: usize,
    /// Ordered, traversal-free file entries.
    pub entries: Vec<AsarEntry>,
}

/// Parse an Electron `asar` Chromium-pickle header, enforcing bounds, recursion depth, and
/// rejecting path-traversal entry names (`/`, `\`, `\0`, `.`, `..`).
pub fn parse_asar(bytes: &[u8]) -> Result<AsarInfo, LoaderError> {
    check_size_cap(bytes.len(), "asar")?;
    if bytes.len() < 16 {
        return Err(parse_err("truncated asar header"));
    }
    let p_hdr_sz = rd_u32_le(bytes, 0)?;
    let p_payload = rd_u32_le(bytes, 4)? as usize;
    let p_inner = rd_u32_le(bytes, 8)? as usize;
    let json_len = rd_u32_le(bytes, 12)? as usize;
    if p_hdr_sz != 4
        || p_payload < 8
        || p_inner.checked_add(4) != Some(p_payload)
        || json_len == 0
        || json_len > MAX_ASAR_HEADER_BYTES
        || json_len.checked_add(4).is_none_or(|v| v > p_inner)
    {
        return Err(parse_err("invalid asar pickle framing"));
    }
    let data_offset = 8usize
        .checked_add(p_payload)
        .filter(|&e| e <= bytes.len())
        .ok_or_else(|| parse_err("asar header extends past EOF"))?;
    let json_bytes = &bytes[16..16 + json_len];
    let root: AsarHeaderNode = serde_json::from_slice(json_bytes)
        .map_err(|e| parse_err(format!("asar header JSON: {e}")))?;
    let payload_len = (bytes.len() - data_offset) as u64;
    let mut entries = Vec::new();
    let mut visited = 0usize;
    let mut path_bytes = 0usize;
    walk_asar_node(
        &root,
        "",
        payload_len,
        0,
        &mut visited,
        &mut path_bytes,
        &mut entries,
    )?;
    entries.sort();
    Ok(AsarInfo {
        header_json_len: json_len as u32,
        data_offset,
        entries,
    })
}

#[derive(Deserialize)]
#[serde(untagged)]
enum AsarOffset {
    Str(String),
    Num(u64),
}

fn deserialize_non_null_files<'de, D>(
    deserializer: D,
) -> Result<Option<BTreeMap<String, AsarHeaderNode>>, D::Error>
where
    D: Deserializer<'de>,
{
    BTreeMap::<String, AsarHeaderNode>::deserialize(deserializer).map(Some)
}

fn deserialize_non_null_offset<'de, D>(deserializer: D) -> Result<Option<AsarOffset>, D::Error>
where
    D: Deserializer<'de>,
{
    AsarOffset::deserialize(deserializer).map(Some)
}

#[derive(Deserialize)]
struct AsarHeaderNode {
    #[serde(default, deserialize_with = "deserialize_non_null_files")]
    files: Option<BTreeMap<String, AsarHeaderNode>>,
    #[serde(default)]
    size: Option<u64>,
    #[serde(default, deserialize_with = "deserialize_non_null_offset")]
    offset: Option<AsarOffset>,
    #[serde(default)]
    unpacked: Option<bool>,
}

fn walk_asar_node(
    node: &AsarHeaderNode,
    prefix: &str,
    payload_len: u64,
    depth: usize,
    visited: &mut usize,
    path_bytes: &mut usize,
    out: &mut Vec<AsarEntry>,
) -> Result<(), LoaderError> {
    if depth > MAX_POLYGLOT_DEPTH {
        return Err(parse_err("asar directory nesting exceeds limit"));
    }
    *visited = visited.saturating_add(1);
    if *visited > MAX_ASAR_NODES {
        return Err(parse_err("asar visited node count exceeds limit"));
    }
    if let Some(map) = &node.files {
        for (name, child) in map {
            if name.is_empty()
                || name == "."
                || name == ".."
                || name.contains('/')
                || name.contains('\\')
                || name.contains('\0')
            {
                return Err(parse_err(format!("asar path traversal segment `{name}`")));
            }
            let added = if prefix.is_empty() {
                name.len()
            } else {
                prefix.len().saturating_add(1).saturating_add(name.len())
            };
            charge_bytes(path_bytes, added, "asar paths")?;
            let next_path = if prefix.is_empty() {
                name.clone()
            } else {
                format!("{prefix}/{name}")
            };
            walk_asar_node(
                child,
                &next_path,
                payload_len,
                depth + 1,
                visited,
                path_bytes,
                out,
            )?;
        }
        return Ok(());
    }
    if prefix.is_empty() {
        return Ok(());
    }
    if out.len() >= MAX_POLYGLOT_ENTRIES {
        return Err(parse_err("asar entry count exceeds limit"));
    }
    let unpacked = node.unpacked.unwrap_or(false);
    let size = node.size.unwrap_or(0);
    let offset = if let Some(ov) = &node.offset {
        let parsed = match ov {
            AsarOffset::Str(s) => s
                .parse::<u64>()
                .map_err(|_e| parse_err("invalid asar file offset"))?,
            AsarOffset::Num(n) => *n,
        };
        if !unpacked && parsed.checked_add(size).is_none_or(|e| e > payload_len) {
            return Err(parse_err(format!(
                "asar entry `{prefix}` out of payload bounds"
            )));
        }
        Some(parsed)
    } else {
        None
    };
    out.push(AsarEntry {
        path: prefix.to_string(),
        offset,
        size,
        unpacked,
    });
    Ok(())
}

/// Parsed Python `.pyc` header + top-level `marshal` code object summary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PythonPycInfo {
    /// 16-bit Python bytecode magic number (e.g. `3495` for Python 3.11, `3531` for 3.12).
    pub magic: u16,
    /// PEP 552 bit field (`0` = timestamp-based, non-zero = hash-based).
    pub bit_field: u32,
    /// `co_argcount` of top-level module code object.
    pub argcount: u32,
    /// `co_code` bytecode length in bytes.
    pub code_len: usize,
    /// Top-level `co_filename`.
    pub filename: String,
    /// Top-level `co_name`.
    pub name: String,
    /// Top-level `co_names` identifier list.
    pub names: Vec<String>,
}

/// Parse a Python 3.8+ `.pyc` header (PEP 552, 16 bytes) and top-level `marshal` code object
/// (strict recursion cap [`MAX_POLYGLOT_DEPTH`]).
pub fn parse_python_pyc(bytes: &[u8]) -> Result<PythonPycInfo, LoaderError> {
    check_size_cap(bytes.len(), "python-pyc")?;
    if bytes.len() < 17 || &bytes[2..4] != b"\r\n" {
        return Err(parse_err("invalid Python .pyc magic or truncated header"));
    }
    let magic = rd_u16_le(bytes, 0)?;
    if !(3400..=3700).contains(&magic) {
        return Err(parse_err(format!("unsupported Python .pyc magic {magic}")));
    }
    let bit_field = rd_u32_le(bytes, 4)?;
    let mut reader = MarshalReader {
        data: bytes,
        pos: 16,
        is_311_plus: magic >= 3450,
        objects: 0,
        str_bytes: 0,
        refs: Vec::new(),
    };
    let val = reader.read_obj(0)?;
    match val {
        MarshalVal::Code(code) => Ok(PythonPycInfo {
            magic,
            bit_field,
            argcount: code.argcount,
            code_len: code.code_len,
            filename: code.filename,
            name: code.name,
            names: code.names,
        }),
        _ => Err(parse_err("top-level .pyc marshal object is not TYPE_CODE")),
    }
}

struct MarshalCode {
    argcount: u32,
    code_len: usize,
    filename: String,
    name: String,
    names: Vec<String>,
}

enum MarshalRef {
    Other,
    Bytes(usize),
    Str(String),
}

enum MarshalVal {
    Null,
    Other,
    Bytes(usize),
    Str(String),
    Seq(Vec<MarshalVal>),
    Code(Box<MarshalCode>),
}

impl MarshalVal {
    fn into_string(self) -> String {
        match self {
            Self::Str(s) => s,
            _ => String::new(),
        }
    }
}

struct MarshalReader<'a> {
    data: &'a [u8],
    pos: usize,
    is_311_plus: bool,
    objects: usize,
    str_bytes: usize,
    refs: Vec<MarshalRef>,
}

impl MarshalReader<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], LoaderError> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.data.len())
            .ok_or_else(|| parse_err("truncated marshal stream"))?;
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, LoaderError> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32, LoaderError> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn read_obj(&mut self, depth: usize) -> Result<MarshalVal, LoaderError> {
        if depth > MAX_POLYGLOT_DEPTH {
            return Err(parse_err("marshal recursion depth exceeded"));
        }
        if self.objects >= MAX_MARSHAL_OBJECTS {
            return Err(parse_err("marshal object count exceeds limit"));
        }
        self.objects += 1;
        let raw = self.u8()?;
        let has_ref = (raw & 0x80) != 0;
        let tag = raw & 0x7f;
        let ref_idx = if has_ref {
            let idx = self.refs.len();
            self.refs.push(MarshalRef::Other);
            Some(idx)
        } else {
            None
        };
        let val = match tag {
            b'0' => MarshalVal::Null,
            b'N' | b'F' | b'T' | b'S' | b'.' => MarshalVal::Other,
            b'r' => {
                let idx = self.u32()? as usize;
                match self.refs.get(idx) {
                    Some(MarshalRef::Str(s)) => {
                        charge_bytes(&mut self.str_bytes, s.len(), "marshal ref string")?;
                        MarshalVal::Str(s.clone())
                    }
                    Some(MarshalRef::Bytes(n)) => MarshalVal::Bytes(*n),
                    Some(MarshalRef::Other) => MarshalVal::Other,
                    None => return Err(parse_err(format!("invalid marshal ref index {idx}"))),
                }
            }
            b'i' => {
                let _skip = self.u32()?;
                MarshalVal::Other
            }
            b'I' | b'g' => {
                let _skip = self.take(8)?;
                MarshalVal::Other
            }
            b'y' => {
                let _skip = self.take(16)?;
                MarshalVal::Other
            }
            b'l' => {
                let ndigits = (self.u32()? as i32).unsigned_abs() as usize;
                let byte_len = ndigits
                    .checked_mul(2)
                    .ok_or_else(|| parse_err("marshal long length overflow"))?;
                let _skip = self.take(byte_len)?;
                MarshalVal::Other
            }
            b'f' => {
                let n = usize::from(self.u8()?);
                let _skip = self.take(n)?;
                MarshalVal::Other
            }
            b'x' => {
                let n1 = usize::from(self.u8()?);
                let _s1 = self.take(n1)?;
                let n2 = usize::from(self.u8()?);
                let _s2 = self.take(n2)?;
                MarshalVal::Other
            }
            b's' => {
                let n = self.u32()? as usize;
                let _skip = self.take(n)?;
                MarshalVal::Bytes(n)
            }
            b't' | b'u' | b'a' | b'A' => {
                let n = self.u32()? as usize;
                charge_bytes(&mut self.str_bytes, n, "marshal string")?;
                let s = String::from_utf8_lossy(self.take(n)?).into_owned();
                MarshalVal::Str(s)
            }
            b'z' | b'Z' => {
                let n = usize::from(self.u8()?);
                charge_bytes(&mut self.str_bytes, n, "marshal string")?;
                let s = String::from_utf8_lossy(self.take(n)?).into_owned();
                MarshalVal::Str(s)
            }
            b'(' | b'[' | b'<' | b'>' => {
                let n = self.u32()? as usize;
                self.read_seq(n, depth + 1)?
            }
            b')' => {
                let n = usize::from(self.u8()?);
                self.read_seq(n, depth + 1)?
            }
            b'{' => {
                let mut closed = false;
                for _ in 0..=MAX_POLYGLOT_ENTRIES {
                    let k = self.read_obj(depth + 1)?;
                    if matches!(k, MarshalVal::Null) {
                        closed = true;
                        break;
                    }
                    let _v = self.read_obj(depth + 1)?;
                }
                if !closed {
                    return Err(parse_err("marshal dict exceeds entry limit"));
                }
                MarshalVal::Other
            }
            b'c' => {
                let argcount = self.u32()?;
                let _posonly = self.u32()?;
                let _kwonly = self.u32()?;
                if !self.is_311_plus {
                    let _nlocals = self.u32()?;
                }
                let _stacksize = self.u32()?;
                let _flags = self.u32()?;
                let code_len = match self.read_obj(depth + 1)? {
                    MarshalVal::Bytes(n) => n,
                    _ => 0,
                };
                let _consts = self.read_obj(depth + 1)?;
                let names = match self.read_obj(depth + 1)? {
                    MarshalVal::Seq(items) => items
                        .into_iter()
                        .map(MarshalVal::into_string)
                        .filter(|s| !s.is_empty())
                        .collect(),
                    _ => Vec::new(),
                };
                let _localsplus = self.read_obj(depth + 1)?;
                if self.is_311_plus {
                    let _kinds = self.read_obj(depth + 1)?;
                } else {
                    let _free = self.read_obj(depth + 1)?;
                    let _cell = self.read_obj(depth + 1)?;
                }
                let filename = self.read_obj(depth + 1)?.into_string();
                let name = self.read_obj(depth + 1)?.into_string();
                if self.is_311_plus {
                    let _qualname = self.read_obj(depth + 1)?;
                }
                let _firstlineno = self.u32()?;
                let _lnotab = self.read_obj(depth + 1)?;
                if self.is_311_plus {
                    let _exctab = self.read_obj(depth + 1)?;
                }
                MarshalVal::Code(Box::new(MarshalCode {
                    argcount,
                    code_len,
                    filename,
                    name,
                    names,
                }))
            }
            other => return Err(parse_err(format!("unsupported marshal tag 0x{other:02x}"))),
        };
        if let Some(idx) = ref_idx {
            let entry = match &val {
                MarshalVal::Str(s) => {
                    charge_bytes(&mut self.str_bytes, s.len(), "marshal ref table")?;
                    MarshalRef::Str(s.clone())
                }
                MarshalVal::Bytes(n) => MarshalRef::Bytes(*n),
                _ => MarshalRef::Other,
            };
            self.refs[idx] = entry;
        }
        Ok(val)
    }

    fn read_seq(&mut self, n: usize, depth: usize) -> Result<MarshalVal, LoaderError> {
        if n > MAX_POLYGLOT_ENTRIES {
            return Err(parse_err("marshal sequence exceeds entry limit"));
        }
        let mut out = Vec::with_capacity(n.min(256));
        for _ in 0..n {
            out.push(self.read_obj(depth)?);
        }
        Ok(MarshalVal::Seq(out))
    }
}

/// [`RuntimeEngine`] for Hermes `.hbc`.
#[derive(Clone, Copy, Debug, Default)]
pub struct HermesHbcEngine;
impl RuntimeEngine for HermesHbcEngine {
    fn kind(&self) -> RuntimeKind {
        RuntimeKind::HermesHbc
    }
    fn detect(&self, b: &[u8]) -> bool {
        b.len() >= 128 && b[0..8] == HERMES_MAGIC.to_le_bytes()
    }
    fn inspect(&self, b: &[u8]) -> Result<RuntimeInspection, LoaderError> {
        let info = parse_hermes_hbc(b)?;
        Ok(RuntimeInspection {
            kind: RuntimeKind::HermesHbc,
            format_version: Some(info.version.to_string()),
            summary: format!(
                "Hermes HBC v{}: {} funcs, {} strings",
                info.version, info.function_count, info.string_count
            ),
            entries: Vec::new(),
            symbols: Vec::new(),
            metadata: BTreeMap::from([
                ("function_count".into(), info.function_count.to_string()),
                ("string_count".into(), info.string_count.to_string()),
                ("source_hash".into(), info.source_hash_hex),
            ]),
            diagnostics: Vec::new(),
        })
    }
}

/// [`RuntimeEngine`] for Flutter / Dart AOT snapshots.
#[derive(Clone, Copy, Debug, Default)]
pub struct FlutterDartAotEngine;
impl RuntimeEngine for FlutterDartAotEngine {
    fn kind(&self) -> RuntimeKind {
        RuntimeKind::FlutterDartAot
    }
    fn detect(&self, b: &[u8]) -> bool {
        b.len() >= 52
            && (b[0..4] == DART_SNAPSHOT_MAGIC_LE.to_le_bytes()
                || b[0..4] == DART_SNAPSHOT_MAGIC_LE.to_be_bytes())
    }
    fn inspect(&self, b: &[u8]) -> Result<RuntimeInspection, LoaderError> {
        let info = parse_dart_aot(b)?;
        Ok(RuntimeInspection {
            kind: RuntimeKind::FlutterDartAot,
            format_version: Some(info.version_hash.clone()),
            summary: format!("Dart snapshot {:?} ({} bytes)", info.kind, info.size),
            entries: info
                .features
                .split_whitespace()
                .map(str::to_string)
                .collect(),
            symbols: Vec::new(),
            metadata: BTreeMap::from([
                ("kind".into(), format!("{:?}", info.kind)),
                ("version_hash".into(), info.version_hash),
            ]),
            diagnostics: Vec::new(),
        })
    }
}

/// [`RuntimeEngine`] for Unity `IL2CPP` `global-metadata.dat`.
#[derive(Clone, Copy, Debug, Default)]
pub struct UnityIl2CppEngine;
impl RuntimeEngine for UnityIl2CppEngine {
    fn kind(&self) -> RuntimeKind {
        RuntimeKind::UnityIl2Cpp
    }
    fn detect(&self, b: &[u8]) -> bool {
        b.len() >= 168 && b[0..4] == IL2CPP_MAGIC.to_le_bytes()
    }
    fn inspect(&self, b: &[u8]) -> Result<RuntimeInspection, LoaderError> {
        let info = parse_il2cpp(b)?;
        Ok(RuntimeInspection {
            kind: RuntimeKind::UnityIl2Cpp,
            format_version: Some(info.version.to_string()),
            summary: format!(
                "IL2CPP metadata v{}: {} strings",
                info.version,
                info.strings.len()
            ),
            entries: info.strings,
            symbols: Vec::new(),
            metadata: BTreeMap::from([
                ("methods_bytes".into(), info.methods_size.to_string()),
                (
                    "typedefs_bytes".into(),
                    info.type_definitions_size.to_string(),
                ),
            ]),
            diagnostics: Vec::new(),
        })
    }
}

/// [`RuntimeEngine`] for Electron `asar`.
#[derive(Clone, Copy, Debug, Default)]
pub struct ElectronAsarEngine;
impl RuntimeEngine for ElectronAsarEngine {
    fn kind(&self) -> RuntimeKind {
        RuntimeKind::ElectronAsar
    }
    fn detect(&self, b: &[u8]) -> bool {
        if b.len() < 17 || &b[0..4] != b"\x04\x00\x00\x00" {
            return false;
        }
        let p = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
        let inner = u32::from_le_bytes([b[8], b[9], b[10], b[11]]);
        p >= 8 && inner.checked_add(4) == Some(p) && b[16] == b'{'
    }
    fn inspect(&self, b: &[u8]) -> Result<RuntimeInspection, LoaderError> {
        let info = parse_asar(b)?;
        Ok(RuntimeInspection {
            kind: RuntimeKind::ElectronAsar,
            format_version: None,
            summary: format!("ASAR: {} file entries", info.entries.len()),
            entries: info.entries.into_iter().map(|e| e.path).collect(),
            symbols: Vec::new(),
            metadata: BTreeMap::from([("data_offset".into(), info.data_offset.to_string())]),
            diagnostics: Vec::new(),
        })
    }
}

/// [`RuntimeEngine`] for Python `.pyc`.
#[derive(Clone, Copy, Debug, Default)]
pub struct PythonPycEngine;
impl RuntimeEngine for PythonPycEngine {
    fn kind(&self) -> RuntimeKind {
        RuntimeKind::PythonPyc
    }
    fn detect(&self, b: &[u8]) -> bool {
        if b.len() < 17 || &b[2..4] != b"\r\n" {
            return false;
        }
        let m = u16::from_le_bytes([b[0], b[1]]);
        (3400..=3700).contains(&m)
    }
    fn inspect(&self, b: &[u8]) -> Result<RuntimeInspection, LoaderError> {
        let info = parse_python_pyc(b)?;
        let symbols = info
            .names
            .iter()
            .map(|n| RuntimeSymbol {
                name: n.clone(),
                address: None,
                size: 0,
                is_import: false,
                is_export: false,
            })
            .collect();
        Ok(RuntimeInspection {
            kind: RuntimeKind::PythonPyc,
            format_version: Some(info.magic.to_string()),
            summary: format!(
                "PYC magic {}: {} ({})",
                info.magic, info.name, info.filename
            ),
            entries: vec![info.filename.clone()],
            symbols,
            metadata: BTreeMap::from([
                ("code_len".into(), info.code_len.to_string()),
                ("argcount".into(), info.argcount.to_string()),
            ]),
            diagnostics: Vec::new(),
        })
    }
}

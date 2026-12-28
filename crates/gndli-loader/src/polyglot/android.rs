//! Clean-room Android container & resource parsers: `AXML`, `resources.arsc`, `DEX`, and `APK`
//! (with APK Signing Block v2/v3/v3.1/v4 detection and strict Ed25519 verification via
//! `ed25519-dalek`; all unverified schemes are tagged [`ApkSigStatus::StructuralOnlyUnverifiedCrypto`]).

use std::collections::{BTreeMap, BTreeSet};
use std::io::Cursor;

use ed25519_dalek::{PUBLIC_KEY_LENGTH, SIGNATURE_LENGTH, Signature, VerifyingKey};
use serde::{Deserialize, Serialize};
use zip::ZipArchive;

use crate::error::LoaderError;
use crate::polyglot::{
    MAX_POLYGLOT_BYTES, MAX_POLYGLOT_ENTRIES, RuntimeEngine, RuntimeInspection, RuntimeKind,
    RuntimeSymbol, charge_bytes, check_size_cap, parse_err, rd_u16_le, rd_u32_le, rd_u64_le,
};

/// 16-byte trailing magic of an APK Signing Block (`"APK Sig Block 42"`).
pub const APK_SIG_BLOCK_MAGIC: &[u8; 16] = b"APK Sig Block 42";

/// APK Signature Scheme v2 block ID.
pub const APK_SIG_ID_V2: u32 = 0x7109_871a;
/// APK Signature Scheme v3 block ID.
pub const APK_SIG_ID_V3: u32 = 0xf053_68c0;
/// APK Signature Scheme v3.1 block ID.
pub const APK_SIG_ID_V3_1: u32 = 0x1b93_ad61;
/// Private, non-colliding Ed25519 signature algorithm ID checked with `ed25519-dalek`.
///
/// Standard AOSP APK Signature Scheme v2/v3 defines no native Ed25519 ID (`0x0301` is
/// `DSA_WITH_SHA256`), so standard non-Ed25519 IDs remain
/// [`ApkSigStatus::StructuralOnlyUnverifiedCrypto`].
pub const APK_SIG_ALGO_ED25519: u32 = 0x8000_0001;
/// ASN.1 SubjectPublicKeyInfo prefix for an Ed25519 public key (12 bytes + 32-byte key).
const ED25519_SPKI_PREFIX: &[u8; 12] = b"\x30\x2a\x30\x05\x06\x03\x2b\x65\x70\x03\x21\x00";

const RES_STRING_POOL_TYPE: u16 = 0x0001;
const RES_TABLE_TYPE: u16 = 0x0002;
const RES_XML_TYPE: u16 = 0x0003;
const RES_XML_START_ELEMENT_TYPE: u16 = 0x0102;
const RES_TABLE_PACKAGE_TYPE: u16 = 0x0200;
const UTF8_FLAG: u32 = 1 << 8;
const MAX_UNCOMPRESSED_APK_BYTES: u64 = (MAX_POLYGLOT_BYTES as u64) * 4;

/// Parsed Android binary XML (`AXML`) summary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AxmlInfo {
    /// Declared total chunk file size in bytes.
    pub declared_size: u32,
    /// Decoded string pool entries (capped at [`MAX_POLYGLOT_ENTRIES`]).
    pub strings: Vec<String>,
    /// Start-element tag names in document order.
    pub elements: Vec<String>,
}

/// Single package header parsed from Android `resources.arsc`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArscPackage {
    /// Numeric package ID (e.g. `0x7f` for application resources).
    pub id: u32,
    /// Package name decoded from the fixed 128-code-unit UTF-16LE field.
    pub name: String,
}

/// Parsed Android `resources.arsc` summary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArscInfo {
    /// Declared total table size in bytes.
    pub declared_size: u32,
    /// Declared package count.
    pub package_count: u32,
    /// Global string pool entries (capped at [`MAX_POLYGLOT_ENTRIES`]).
    pub strings: Vec<String>,
    /// Parsed package headers.
    pub packages: Vec<ArscPackage>,
}

/// Parse an Android binary XML (`AXML`) chunk buffer.
pub fn parse_axml(bytes: &[u8]) -> Result<AxmlInfo, LoaderError> {
    check_size_cap(bytes.len(), "axml")?;
    let ctype = rd_u16_le(bytes, 0)?;
    let hdr_sz = usize::from(rd_u16_le(bytes, 2)?);
    let declared_size = rd_u32_le(bytes, 4)?;
    if ctype != RES_XML_TYPE
        || hdr_sz < 8
        || (declared_size as usize) > bytes.len()
        || hdr_sz > declared_size as usize
    {
        return Err(parse_err("invalid AXML root chunk header"));
    }
    let limit = declared_size as usize;
    let mut strings = Vec::new();
    let mut elements = Vec::new();
    let mut str_budget = 0usize;
    let mut pos = hdr_sz;
    while pos + 8 <= limit {
        let t = rd_u16_le(bytes, pos)?;
        let h = usize::from(rd_u16_le(bytes, pos + 2)?);
        let sz = rd_u32_le(bytes, pos + 4)? as usize;
        if sz < 8 || h > sz || pos.checked_add(sz).is_none_or(|e| e > limit) {
            return Err(parse_err(format!("invalid AXML subchunk at {pos:#x}")));
        }
        match t {
            RES_STRING_POOL_TYPE if strings.is_empty() => {
                strings = parse_res_string_pool(&bytes[pos..pos + sz], &mut str_budget)?;
            }
            RES_XML_START_ELEMENT_TYPE if sz >= h + 8 && elements.len() < MAX_POLYGLOT_ENTRIES => {
                let name_idx = rd_u32_le(bytes, pos + h + 4)? as usize;
                if let Some(tag) = strings.get(name_idx) {
                    charge_bytes(&mut str_budget, tag.len(), "AXML")?;
                    elements.push(tag.clone());
                }
            }
            _ => {}
        }
        pos += sz;
    }
    Ok(AxmlInfo {
        declared_size,
        strings,
        elements,
    })
}

/// Parse an Android `resources.arsc` resource table buffer.
pub fn parse_arsc(bytes: &[u8]) -> Result<ArscInfo, LoaderError> {
    check_size_cap(bytes.len(), "arsc")?;
    let ctype = rd_u16_le(bytes, 0)?;
    let hdr_sz = usize::from(rd_u16_le(bytes, 2)?);
    let declared_size = rd_u32_le(bytes, 4)?;
    if ctype != RES_TABLE_TYPE
        || hdr_sz < 12
        || (declared_size as usize) > bytes.len()
        || hdr_sz > declared_size as usize
    {
        return Err(parse_err("invalid ARSC root chunk header"));
    }
    let package_count = rd_u32_le(bytes, 8)?;
    let limit = declared_size as usize;
    let mut strings = Vec::new();
    let mut packages = Vec::new();
    let mut pos = hdr_sz;
    while pos + 8 <= limit {
        let t = rd_u16_le(bytes, pos)?;
        let h = usize::from(rd_u16_le(bytes, pos + 2)?);
        let sz = rd_u32_le(bytes, pos + 4)? as usize;
        if sz < 8 || h > sz || pos.checked_add(sz).is_none_or(|e| e > limit) {
            return Err(parse_err(format!("invalid ARSC subchunk at {pos:#x}")));
        }
        match t {
            RES_STRING_POOL_TYPE if strings.is_empty() => {
                let mut str_budget = 0usize;
                strings = parse_res_string_pool(&bytes[pos..pos + sz], &mut str_budget)?;
            }
            RES_TABLE_PACKAGE_TYPE if packages.len() < MAX_POLYGLOT_ENTRIES && sz >= 268 => {
                let id = rd_u32_le(bytes, pos + 8)?;
                let mut units = Vec::with_capacity(128);
                for i in 0..128 {
                    let u = rd_u16_le(bytes, pos + 12 + i * 2)?;
                    if u == 0 {
                        break;
                    }
                    units.push(u);
                }
                let name = String::from_utf16_lossy(&units);
                packages.push(ArscPackage { id, name });
            }
            _ => {}
        }
        pos += sz;
    }
    Ok(ArscInfo {
        declared_size,
        package_count,
        strings,
        packages,
    })
}

fn parse_res_string_pool(chunk: &[u8], str_budget: &mut usize) -> Result<Vec<String>, LoaderError> {
    if chunk.len() < 28 {
        return Err(parse_err("truncated ResStringPool header"));
    }
    let count = rd_u32_le(chunk, 8)? as usize;
    if count > MAX_POLYGLOT_ENTRIES {
        return Err(parse_err("ResStringPool string count exceeds limit"));
    }
    let flags = rd_u32_le(chunk, 16)?;
    let strings_start = rd_u32_le(chunk, 20)? as usize;
    let is_utf8 = (flags & UTF8_FLAG) != 0;
    let hdr_sz = usize::from(rd_u16_le(chunk, 2)?);
    if hdr_sz < 28 || strings_start > chunk.len() || hdr_sz > strings_start {
        return Err(parse_err("invalid ResStringPool header/strings_start"));
    }
    let mut out = Vec::with_capacity(count.min(4_096));
    for i in 0..count {
        let off_pos = hdr_sz
            .checked_add(i * 4)
            .ok_or_else(|| parse_err("pool offset overflow"))?;
        if off_pos.checked_add(4).is_none_or(|e| e > strings_start) {
            return Err(parse_err("ResStringPool offset table truncated"));
        }
        let rel = rd_u32_le(chunk, off_pos)? as usize;
        let mut p = strings_start
            .checked_add(rel)
            .ok_or_else(|| parse_err("pool string overflow"))?;
        if p >= chunk.len() {
            return Err(parse_err("ResStringPool string out of bounds"));
        }
        if is_utf8 {
            let (_, n1) = read_res_len8(chunk, p)?;
            let (byte_len, n2) = read_res_len8(chunk, n1)?;
            p = n2;
            let end = p
                .checked_add(byte_len)
                .filter(|&e| e <= chunk.len())
                .ok_or_else(|| parse_err("ResStringPool UTF-8 string truncated"))?;
            charge_bytes(str_budget, byte_len.max(1), "ResStringPool")?;
            out.push(String::from_utf8_lossy(&chunk[p..end]).into_owned());
        } else {
            let (char_len, n1) = read_res_len16(chunk, p)?;
            p = n1;
            let byte_len = char_len
                .checked_mul(2)
                .ok_or_else(|| parse_err("utf16 len overflow"))?;
            let _end = p
                .checked_add(byte_len)
                .filter(|&e| e <= chunk.len())
                .ok_or_else(|| parse_err("ResStringPool UTF-16 string truncated"))?;
            charge_bytes(str_budget, byte_len.max(1), "ResStringPool")?;
            let mut units = Vec::with_capacity(char_len);
            for j in 0..char_len {
                units.push(rd_u16_le(chunk, p + j * 2)?);
            }
            out.push(String::from_utf16_lossy(&units));
        }
    }
    Ok(out)
}

fn read_res_len8(b: &[u8], p: usize) -> Result<(usize, usize), LoaderError> {
    let first = *b.get(p).ok_or_else(|| parse_err("truncated utf8 len"))?;
    if first & 0x80 == 0 {
        Ok((usize::from(first), p + 1))
    } else {
        let second = *b
            .get(p + 1)
            .ok_or_else(|| parse_err("truncated utf8 len hi"))?;
        Ok((
            (usize::from(first & 0x7f) << 8) | usize::from(second),
            p + 2,
        ))
    }
}

fn read_res_len16(b: &[u8], p: usize) -> Result<(usize, usize), LoaderError> {
    let first = rd_u16_le(b, p)?;
    if first & 0x8000 == 0 {
        Ok((usize::from(first), p + 2))
    } else {
        let second = rd_u16_le(b, p + 2)?;
        Ok((
            (usize::from(first & 0x7fff) << 16) | usize::from(second),
            p + 4,
        ))
    }
}

/// Basic Dalvik bytecode opcode metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DalvikOpcodeMeta {
    /// Opcode byte (`0x00..=0xff`).
    pub opcode: u8,
    /// Mnemonic name.
    pub mnemonic: &'static str,
    /// Instruction width in 16-bit code units.
    pub code_units: u8,
    /// `true` if this opcode is a branch, invocation, return, or throw.
    pub is_control_flow: bool,
}

/// Return clean-room metadata for common Dalvik opcodes (unknown/reserved return `"unknown"`).
#[must_use]
pub const fn dalvik_opcode_meta(op: u8) -> DalvikOpcodeMeta {
    let (mnemonic, code_units, is_control_flow) = match op {
        0x00 => ("nop", 1, false),
        0x01 => ("move", 1, false),
        0x07 => ("move-object", 1, false),
        0x0a => ("move-result", 1, false),
        0x0c => ("move-result-object", 1, false),
        0x0e => ("return-void", 1, true),
        0x0f => ("return", 1, true),
        0x11 => ("return-object", 1, true),
        0x12 => ("const/4", 1, false),
        0x13 => ("const/16", 2, false),
        0x14 => ("const", 3, false),
        0x1a => ("const-string", 2, false),
        0x1c => ("const-class", 2, false),
        0x22 => ("new-instance", 2, false),
        0x27 => ("throw", 1, true),
        0x28 => ("goto", 1, true),
        0x32 => ("if-eq", 2, true),
        0x33 => ("if-ne", 2, true),
        0x38 => ("if-eqz", 2, true),
        0x39 => ("if-nez", 2, true),
        0x6e => ("invoke-virtual", 3, true),
        0x6f => ("invoke-super", 3, true),
        0x70 => ("invoke-direct", 3, true),
        0x71 => ("invoke-static", 3, true),
        0x72 => ("invoke-interface", 3, true),
        _ => ("unknown", 1, false),
    };
    DalvikOpcodeMeta {
        opcode: op,
        mnemonic,
        code_units,
        is_control_flow,
    }
}

/// Parsed DEX header (`0x70` bytes).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DexHeader {
    /// Version digits (`"035"`..=`"041"`).
    pub version: String,
    /// Declared file size.
    pub file_size: u32,
    /// Header size (`0x70`).
    pub header_size: u32,
    /// Number of strings.
    pub string_ids_size: u32,
    /// Number of types.
    pub type_ids_size: u32,
    /// Number of protos.
    pub proto_ids_size: u32,
    /// Number of fields.
    pub field_ids_size: u32,
    /// Number of methods.
    pub method_ids_size: u32,
    /// Number of class definitions.
    pub class_defs_size: u32,
}

/// Single DEX class definition summary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DexClass {
    /// Class descriptor (e.g. `Lcom/example/Foo;`).
    pub descriptor: String,
    /// Optional superclass descriptor.
    pub superclass: Option<String>,
    /// Optional source filename.
    pub source_file: Option<String>,
    /// Access flags bitmask.
    pub access_flags: u32,
}

/// Single DEX method ID summary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DexMethod {
    /// Defining class descriptor.
    pub class_descriptor: String,
    /// Method name.
    pub name: String,
    /// Proto shorty descriptor (when available).
    pub shorty: String,
}

/// Parsed DEX summary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DexInfo {
    /// Header fields.
    pub header: DexHeader,
    /// Decoded strings (capped at [`MAX_POLYGLOT_ENTRIES`]).
    pub strings: Vec<String>,
    /// Type descriptors.
    pub types: Vec<String>,
    /// Class definitions.
    pub classes: Vec<DexClass>,
    /// Method identifiers.
    pub methods: Vec<DexMethod>,
}

/// Parse a Dalvik Executable (`dex\n035\0`..`dex\n041\0`).
pub fn parse_dex(bytes: &[u8]) -> Result<DexInfo, LoaderError> {
    check_size_cap(bytes.len(), "dex")?;
    if bytes.len() < 0x70 || &bytes[0..4] != b"dex\n" || bytes[7] != 0 {
        return Err(parse_err("invalid DEX magic"));
    }
    let ver_str =
        core::str::from_utf8(&bytes[4..7]).map_err(|_e| parse_err("non-UTF8 DEX version"))?;
    let ver_num: u32 = ver_str
        .parse()
        .map_err(|_e| parse_err("invalid DEX version"))?;
    if !(35..=41).contains(&ver_num) {
        return Err(parse_err(format!("unsupported DEX version {ver_str}")));
    }
    let expected_hdr: u32 = if ver_num >= 41 { 0x78 } else { 0x70 };
    if bytes.len() < expected_hdr as usize {
        return Err(parse_err("truncated DEX header"));
    }
    let file_size = rd_u32_le(bytes, 32)?;
    let header_size = rd_u32_le(bytes, 36)?;
    let endian_tag = rd_u32_le(bytes, 40)?;
    if header_size != expected_hdr
        || endian_tag != 0x1234_5678
        || (file_size as usize) > bytes.len()
        || file_size < expected_hdr
    {
        return Err(parse_err("invalid DEX header invariants"));
    }
    let str_n = rd_u32_le(bytes, 56)?;
    let str_off = rd_u32_le(bytes, 60)? as usize;
    let type_n = rd_u32_le(bytes, 64)?;
    let type_off = rd_u32_le(bytes, 68)? as usize;
    let proto_n = rd_u32_le(bytes, 72)?;
    let proto_off = rd_u32_le(bytes, 76)? as usize;
    let field_n = rd_u32_le(bytes, 80)?;
    let meth_n = rd_u32_le(bytes, 88)?;
    let meth_off = rd_u32_le(bytes, 92)? as usize;
    let cls_n = rd_u32_le(bytes, 96)?;
    let cls_off = rd_u32_le(bytes, 100)? as usize;
    let limit = file_size as usize;

    let mut budget = 0usize;
    let take_str = |tbl: &[String], idx: usize, b: &mut usize| -> Result<String, LoaderError> {
        let s = tbl.get(idx).map_or("", String::as_str);
        charge_bytes(b, s.len(), "DEX strings")?;
        Ok(s.to_string())
    };
    let take_opt =
        |tbl: &[String], idx: u32, b: &mut usize| -> Result<Option<String>, LoaderError> {
            match (idx != u32::MAX).then(|| tbl.get(idx as usize)).flatten() {
                Some(s) => {
                    charge_bytes(b, s.len(), "DEX strings")?;
                    Ok(Some(s.clone()))
                }
                None => Ok(None),
            }
        };
    let mut strings = Vec::with_capacity((str_n as usize).min(4_096));
    let checked_tbl = |base: usize, idx: usize, stride: usize| -> Result<usize, LoaderError> {
        let off = idx
            .checked_mul(stride)
            .and_then(|d| base.checked_add(d))
            .ok_or_else(|| parse_err("DEX table offset overflow"))?;
        if off.checked_add(stride).is_none_or(|e| e > limit) {
            return Err(parse_err("DEX table entry out of bounds"));
        }
        Ok(off)
    };
    for i in 0..(str_n as usize).min(MAX_POLYGLOT_ENTRIES) {
        let doff = rd_u32_le(bytes, checked_tbl(str_off, i, 4)?)? as usize;
        if doff >= limit {
            return Err(parse_err("DEX string_data_off out of bounds"));
        }
        let (_utf16_len, start) = skip_dex_uleb128(bytes, doff, limit)?;
        let nul = bytes[start..limit]
            .iter()
            .position(|&c| c == 0)
            .ok_or_else(|| parse_err("unterminated DEX string"))?;
        charge_bytes(&mut budget, nul, "DEX strings")?;
        strings.push(String::from_utf8_lossy(&bytes[start..start + nul]).into_owned());
    }
    let mut types = Vec::with_capacity((type_n as usize).min(4_096));
    for i in 0..(type_n as usize).min(MAX_POLYGLOT_ENTRIES) {
        let idx = rd_u32_le(bytes, checked_tbl(type_off, i, 4)?)? as usize;
        types.push(take_str(&strings, idx, &mut budget)?);
    }
    let mut protos = Vec::with_capacity((proto_n as usize).min(4_096));
    for i in 0..(proto_n as usize).min(MAX_POLYGLOT_ENTRIES) {
        let sidx = rd_u32_le(bytes, checked_tbl(proto_off, i, 12)?)? as usize;
        protos.push(take_str(&strings, sidx, &mut budget)?);
    }
    let mut classes = Vec::with_capacity((cls_n as usize).min(4_096));
    for i in 0..(cls_n as usize).min(MAX_POLYGLOT_ENTRIES) {
        let base = checked_tbl(cls_off, i, 32)?;
        classes.push(DexClass {
            descriptor: take_str(&types, rd_u32_le(bytes, base)? as usize, &mut budget)?,
            superclass: take_opt(&types, rd_u32_le(bytes, base + 8)?, &mut budget)?,
            source_file: take_opt(&strings, rd_u32_le(bytes, base + 16)?, &mut budget)?,
            access_flags: rd_u32_le(bytes, base + 4)?,
        });
    }
    let mut methods = Vec::with_capacity((meth_n as usize).min(4_096));
    for i in 0..(meth_n as usize).min(MAX_POLYGLOT_ENTRIES) {
        let base = checked_tbl(meth_off, i, 8)?;
        let cidx = usize::from(rd_u16_le(bytes, base)?);
        let pidx = usize::from(rd_u16_le(bytes, base + 2)?);
        let nidx = rd_u32_le(bytes, base + 4)? as usize;
        methods.push(DexMethod {
            class_descriptor: take_str(&types, cidx, &mut budget)?,
            name: take_str(&strings, nidx, &mut budget)?,
            shorty: take_str(&protos, pidx, &mut budget)?,
        });
    }
    Ok(DexInfo {
        header: DexHeader {
            version: ver_str.to_string(),
            file_size,
            header_size,
            string_ids_size: str_n,
            type_ids_size: type_n,
            proto_ids_size: proto_n,
            field_ids_size: field_n,
            method_ids_size: meth_n,
            class_defs_size: cls_n,
        },
        strings,
        types,
        classes,
        methods,
    })
}

fn skip_dex_uleb128(b: &[u8], mut p: usize, limit: usize) -> Result<(u32, usize), LoaderError> {
    let mut val = 0u32;
    for shift in (0..35).step_by(7) {
        if p >= limit {
            return Err(parse_err("truncated DEX uleb128"));
        }
        let byte = b[p];
        p += 1;
        if shift == 28 && byte > 0x0f {
            return Err(parse_err("DEX uleb128 overflow"));
        }
        val |= u32::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Ok((val, p));
        }
    }
    Err(parse_err("overlong DEX uleb128"))
}

/// Detected APK signature scheme.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ApkSigScheme {
    /// Legacy v1 JAR signing (`META-INF/*.SF`/`*.RSA`/`*.EC`/`*.DSA`).
    V1Jar,
    /// APK Signature Scheme v2 (`0x7109871a`).
    V2,
    /// APK Signature Scheme v3 (`0xf05368c0`).
    V3,
    /// APK Signature Scheme v3.1 (`0x1b93ad61`).
    V3_1,
    /// APK Signature Scheme v4 companion `.idsig`.
    V4,
    /// Unrecognized APK Signing Block pair ID.
    Unknown(u32),
}

/// Honest cryptographic verification status of an APK signature entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ApkSigStatus {
    /// Verified strictly using `ed25519-dalek` (`verify_strict`) over each signer's
    /// `signed_data` blob (whole-APK ZIP chunk digests and certificate chains are not verified).
    VerifiedEd25519,
    /// Ed25519 signature was present and failed strict cryptographic verification.
    InvalidEd25519(String),
    /// Block structure parsed, but cryptographic verification was NOT performed (e.g. RSA/ECDSA/v1 JAR).
    StructuralOnlyUnverifiedCrypto,
}

/// Single detected APK signature block or v1 JAR descriptor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApkSignatureInfo {
    /// Scheme identifier.
    pub scheme: ApkSigScheme,
    /// Raw APK Signing Block pair ID (`0` for v1 JAR).
    pub block_id: u32,
    /// Honest verification status.
    pub status: ApkSigStatus,
    /// Short descriptive detail.
    pub detail: String,
}

/// Parsed APK summary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApkInfo {
    /// Sorted archive member names.
    pub entries: Vec<String>,
    /// Total declared uncompressed bytes across all entries.
    pub total_uncompressed_bytes: u64,
    /// `true` if `AndroidManifest.xml` is present.
    pub has_manifest: bool,
    /// `true` if `resources.arsc` is present.
    pub has_resources: bool,
    /// Detected `classes*.dex` entry names.
    pub dex_files: Vec<String>,
    /// Detected native libraries (`lib/<abi>/*.so`).
    pub native_libs: Vec<String>,
    /// Detected signature blocks/entries with honest verification status.
    pub signatures: Vec<ApkSignatureInfo>,
    /// Non-fatal diagnostics (e.g. zip-slip entry paths rejected).
    pub diagnostics: Vec<String>,
}

/// Companion APK v4 `.idsig` header summary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApkV4IdSig {
    /// Format version (`2`).
    pub version: u32,
    /// Hashing info byte length.
    pub hashing_info_len: u32,
    /// Signing info byte length.
    pub signing_info_len: u32,
    /// Honest status (v4 verification requires streaming APK fs-verity tree + cert).
    pub status: ApkSigStatus,
}

/// Strictly verify an Ed25519 signature over `signed_data` using `ed25519-dalek::verify_strict`.
#[must_use]
pub fn verify_apk_ed25519_signature(
    signed_data: &[u8],
    pubkey: &[u8; PUBLIC_KEY_LENGTH],
    sig_bytes: &[u8; SIGNATURE_LENGTH],
) -> ApkSigStatus {
    let vk = match VerifyingKey::from_bytes(pubkey) {
        Ok(k) => k,
        Err(err) => return ApkSigStatus::InvalidEd25519(format!("invalid public key: {err}")),
    };
    let sig = Signature::from_bytes(sig_bytes);
    match vk.verify_strict(signed_data, &sig) {
        Ok(()) => ApkSigStatus::VerifiedEd25519,
        Err(err) => ApkSigStatus::InvalidEd25519(format!("signature verify failed: {err}")),
    }
}

/// Parse an APK v4 companion `.idsig` header (version `2`, bounds-checked).
pub fn parse_apk_v4_idsig(bytes: &[u8]) -> Result<ApkV4IdSig, LoaderError> {
    check_size_cap(bytes.len(), "apk-v4-idsig")?;
    let version = rd_u32_le(bytes, 0)?;
    if version != 2 {
        return Err(parse_err(format!(
            "unsupported APK v4 idsig version {version}"
        )));
    }
    let hashing_info_len = rd_u32_le(bytes, 4)?;
    let off = 8usize
        .checked_add(hashing_info_len as usize)
        .filter(|&e| e.checked_add(4).is_some_and(|x| x <= bytes.len()))
        .ok_or_else(|| parse_err("truncated APK v4 hashing_info"))?;
    let signing_info_len = rd_u32_le(bytes, off)?;
    let _end = off
        .checked_add(4)
        .and_then(|v| v.checked_add(signing_info_len as usize))
        .filter(|&e| e <= bytes.len())
        .ok_or_else(|| parse_err("truncated APK v4 signing_info"))?;
    Ok(ApkV4IdSig {
        version,
        hashing_info_len,
        signing_info_len,
        status: ApkSigStatus::StructuralOnlyUnverifiedCrypto,
    })
}

/// Parse an Android APK ZIP container, rejecting zip bombs and detecting APK Signing Block
/// v2/v3/v3.1/v1 signatures (verifying Ed25519 strictly when present).
pub fn parse_apk(bytes: &[u8]) -> Result<ApkInfo, LoaderError> {
    check_size_cap(bytes.len(), "apk")?;
    let mut archive =
        ZipArchive::new(Cursor::new(bytes)).map_err(|e| parse_err(format!("zip open: {e}")))?;
    if archive.len() > MAX_POLYGLOT_ENTRIES {
        return Err(parse_err("APK entry count exceeds limit"));
    }
    let mut entries = BTreeSet::new();
    let mut dex_files = Vec::new();
    let mut native_libs = Vec::new();
    let mut v1_markers = Vec::new();
    let mut diagnostics = Vec::new();
    let mut total_uncomp = 0u64;
    for i in 0..archive.len() {
        let f = archive
            .by_index_raw(i)
            .map_err(|e| parse_err(format!("zip entry {i}: {e}")))?;
        let name = f
            .name()
            .map_err(|e| parse_err(format!("zip entry name {i}: {e}")))?
            .into_owned();
        total_uncomp = total_uncomp.saturating_add(f.size());
        if total_uncomp > MAX_UNCOMPRESSED_APK_BYTES {
            return Err(parse_err(
                "APK total uncompressed size exceeds zip-bomb cap",
            ));
        }
        if name.starts_with('/')
            || name.contains('\\')
            || name.contains('\0')
            || name.split('/').any(|s| s == "." || s == "..")
        {
            diagnostics.push(format!("rejected traversal zip entry `{name}`"));
            continue;
        }
        if name.starts_with("classes") && name.ends_with(".dex") && !name.contains('/') {
            dex_files.push(name.clone());
        } else if name.starts_with("lib/") && name.ends_with(".so") {
            native_libs.push(name.clone());
        } else if name.starts_with("META-INF/")
            && (name.ends_with(".SF")
                || name.ends_with(".RSA")
                || name.ends_with(".EC")
                || name.ends_with(".DSA"))
        {
            v1_markers.push(name.clone());
        }
        let _ins = entries.insert(name);
    }
    dex_files.sort();
    native_libs.sort();
    v1_markers.sort();

    let mut signatures = Vec::new();
    if !v1_markers.is_empty() {
        signatures.push(ApkSignatureInfo {
            scheme: ApkSigScheme::V1Jar,
            block_id: 0,
            status: ApkSigStatus::StructuralOnlyUnverifiedCrypto,
            detail: format!("META-INF entries: {}", v1_markers.join(", ")),
        });
    }
    if let Some(cd_off) = find_zip_cd_offset(bytes)
        && cd_off >= 32
        && cd_off <= bytes.len()
        && bytes.get(cd_off - 16..cd_off) == Some(APK_SIG_BLOCK_MAGIC.as_slice())
    {
        let size_of_block_u64 = rd_u64_le(bytes, cd_off - 24)?;
        if let Ok(size_of_block) = usize::try_from(size_of_block_u64)
            && size_of_block >= 24
            && size_of_block.checked_add(8).is_some_and(|v| v <= cd_off)
        {
            let block_start = cd_off - size_of_block - 8;
            let leading_size = rd_u64_le(bytes, block_start)?;
            if leading_size == size_of_block_u64 {
                let pairs_end = cd_off - 24;
                let mut p = block_start + 8;
                while p + 12 <= pairs_end && signatures.len() < 128 {
                    let Ok(pair_len) = usize::try_from(rd_u64_le(bytes, p)?) else {
                        diagnostics.push("APK Signing Block pair length overflow".to_string());
                        break;
                    };
                    p += 8;
                    if pair_len < 4 || p.checked_add(pair_len).is_none_or(|e| e > pairs_end) {
                        diagnostics.push("truncated APK Signing Block pair".to_string());
                        break;
                    }
                    let id = rd_u32_le(bytes, p)?;
                    let val = &bytes[p + 4..p + pair_len];
                    let scheme = match id {
                        APK_SIG_ID_V2 => ApkSigScheme::V2,
                        APK_SIG_ID_V3 => ApkSigScheme::V3,
                        APK_SIG_ID_V3_1 => ApkSigScheme::V3_1,
                        other => ApkSigScheme::Unknown(other),
                    };
                    let (status, detail) = if matches!(scheme, ApkSigScheme::V2 | ApkSigScheme::V3)
                    {
                        inspect_apk_v2_v3_signer(val, matches!(scheme, ApkSigScheme::V3))
                    } else {
                        (
                            ApkSigStatus::StructuralOnlyUnverifiedCrypto,
                            format!("{} bytes", val.len()),
                        )
                    };
                    signatures.push(ApkSignatureInfo {
                        scheme,
                        block_id: id,
                        status,
                        detail,
                    });
                    p += pair_len;
                }
                if p + 12 <= pairs_end && signatures.len() >= 128 {
                    diagnostics.push("APK Signing Block pair cap (128) reached".to_string());
                }
            } else {
                diagnostics.push("APK Signing Block leading/trailing size mismatch".to_string());
            }
        }
    }

    Ok(ApkInfo {
        has_manifest: entries.contains("AndroidManifest.xml"),
        has_resources: entries.contains("resources.arsc"),
        entries: entries.into_iter().collect(),
        total_uncompressed_bytes: total_uncomp,
        dex_files,
        native_libs,
        signatures,
        diagnostics,
    })
}

fn find_zip_cd_offset(bytes: &[u8]) -> Option<usize> {
    if bytes.len() < 22 {
        return None;
    }
    let min_pos = bytes.len().saturating_sub(22 + 65_535);
    for pos in (min_pos..=bytes.len() - 22).rev() {
        if bytes.get(pos..pos + 4) == Some(b"PK\x05\x06".as_slice()) {
            let comment_len = usize::from(u16::from_le_bytes([bytes[pos + 20], bytes[pos + 21]]));
            if pos + 22 + comment_len == bytes.len() {
                let cd_off = u32::from_le_bytes([
                    bytes[pos + 16],
                    bytes[pos + 17],
                    bytes[pos + 18],
                    bytes[pos + 19],
                ]);
                return Some(cd_off as usize);
            }
        }
    }
    None
}

fn read_lp(buf: &[u8], off: usize) -> Option<(&[u8], usize)> {
    let len = u32::from_le_bytes(buf.get(off..off + 4)?.try_into().ok()?) as usize; // HYGIENE: length-prefixed slice checked for bounds
    let start = off + 4;
    let end = start.checked_add(len)?;
    Some((buf.get(start..end)?, end))
}

fn unv_sig(msg: &str) -> (ApkSigStatus, String) {
    (
        ApkSigStatus::StructuralOnlyUnverifiedCrypto,
        msg.to_string(),
    )
}

fn inspect_apk_v2_v3_signer(val: &[u8], is_v3: bool) -> (ApkSigStatus, String) {
    let Some((signers, signers_end)) = read_lp(val, 0) else {
        return unv_sig("malformed signers sequence");
    };
    let (mut pos, mut count, mut all_verified, mut details) =
        (0usize, 0usize, signers_end == val.len(), Vec::new());
    while pos < signers.len() {
        let Some((signer, next)) = read_lp(signers, pos) else {
            return unv_sig("truncated signers sequence");
        };
        pos = next;
        count += 1;
        let (st, detail) = inspect_single_apk_signer(signer, is_v3);
        if matches!(st, ApkSigStatus::InvalidEd25519(_)) {
            return (st, format!("signer[{count}]: {detail}"));
        }
        all_verified &= matches!(st, ApkSigStatus::VerifiedEd25519);
        details.push(detail);
        if count >= MAX_POLYGLOT_ENTRIES {
            all_verified = false;
            break;
        }
    }
    if count == 0 {
        return unv_sig("empty signers sequence");
    }
    let st = if all_verified {
        ApkSigStatus::VerifiedEd25519
    } else {
        ApkSigStatus::StructuralOnlyUnverifiedCrypto
    };
    (st, details.join("; "))
}

fn inspect_single_apk_signer(signer: &[u8], is_v3: bool) -> (ApkSigStatus, String) {
    let Some((signed_data, p1)) = read_lp(signer, 0) else {
        return unv_sig("missing signed_data");
    };
    let (mut sigs_off, mut all_verified) = (p1, true);
    if is_v3 {
        let Some(sdk_end) = p1.checked_add(8).filter(|&e| e <= signer.len()) else {
            return unv_sig("missing v3 minSDK/maxSDK");
        };
        let min_s =
            u32::from_le_bytes([signer[p1], signer[p1 + 1], signer[p1 + 2], signer[p1 + 3]]);
        let max_s = u32::from_le_bytes([
            signer[p1 + 4],
            signer[p1 + 5],
            signer[p1 + 6],
            signer[p1 + 7],
        ]);
        all_verified &= min_s <= max_s;
        sigs_off = sdk_end;
    }
    let Some((sigs_seq, p2)) = read_lp(signer, sigs_off) else {
        return unv_sig("missing signatures");
    };
    let Some((pubkey_raw, p3)) = read_lp(signer, p2) else {
        return unv_sig("missing public_key");
    };
    all_verified &= p3 == signer.len();
    let pk_arr: Option<[u8; 32]> = if pubkey_raw.len() == 32 {
        // HYGIENE: exact 32-byte raw Ed25519 key
        pubkey_raw.try_into().ok()
    } else if pubkey_raw.len() == 44 && pubkey_raw.starts_with(ED25519_SPKI_PREFIX) {
        // HYGIENE: exact 44-byte X.509 SPKI Ed25519 key
        pubkey_raw[12..44].try_into().ok()
    } else {
        None
    };
    let (mut sp, mut algos, mut saw_ed25519) = (0usize, Vec::new(), false);
    while sp < sigs_seq.len() {
        let Some((sig_rec, next)) = read_lp(sigs_seq, sp) else {
            return unv_sig("truncated signatures sequence");
        };
        sp = next;
        if sig_rec.len() < 4 {
            all_verified = false;
            continue;
        }
        let algo = u32::from_le_bytes([sig_rec[0], sig_rec[1], sig_rec[2], sig_rec[3]]);
        algos.push(format!("{algo:#06x}"));
        if algo != APK_SIG_ALGO_ED25519 {
            all_verified = false;
            continue;
        }
        saw_ed25519 = true;
        let Some((sig_bytes, sig_end)) = read_lp(sig_rec, 4) else {
            return (
                ApkSigStatus::InvalidEd25519("truncated signature bytes".into()),
                "ed25519".into(),
            );
        };
        all_verified &= sig_end == sig_rec.len();
        let (Some(pk), Ok(sig_arr)) = (pk_arr, <[u8; 64]>::try_from(sig_bytes)) else {
            return (
                ApkSigStatus::InvalidEd25519("bad Ed25519 key/sig length".into()),
                "ed25519".into(),
            );
        };
        let st = verify_apk_ed25519_signature(signed_data, &pk, &sig_arr);
        if matches!(st, ApkSigStatus::InvalidEd25519(_)) {
            return (st, "ed25519".into());
        }
    }
    if saw_ed25519 && all_verified {
        (
            ApkSigStatus::VerifiedEd25519,
            format!("ed25519 verified over {}B signed_data", signed_data.len()),
        )
    } else {
        unv_sig(&format!("algos=[{}] (not fully verified)", algos.join(",")))
    }
}

/// [`RuntimeEngine`] for Android `AXML`.
#[derive(Clone, Copy, Debug, Default)]
pub struct AndroidAxmlEngine;
impl RuntimeEngine for AndroidAxmlEngine {
    fn kind(&self) -> RuntimeKind {
        RuntimeKind::AndroidAxml
    }
    fn detect(&self, b: &[u8]) -> bool {
        b.len() >= 8 && b[0] == 0x03 && b[1] == 0x00 && b[2] >= 8 && b[3] == 0x00
    }
    fn inspect(&self, b: &[u8]) -> Result<RuntimeInspection, LoaderError> {
        let info = parse_axml(b)?;
        Ok(RuntimeInspection {
            kind: RuntimeKind::AndroidAxml,
            format_version: None,
            summary: format!(
                "AXML: {} strings, {} elements",
                info.strings.len(),
                info.elements.len()
            ),
            entries: info.elements,
            symbols: Vec::new(),
            metadata: BTreeMap::from([("strings".into(), info.strings.len().to_string())]),
            diagnostics: Vec::new(),
        })
    }
}

/// [`RuntimeEngine`] for Android `resources.arsc`.
#[derive(Clone, Copy, Debug, Default)]
pub struct AndroidArscEngine;
impl RuntimeEngine for AndroidArscEngine {
    fn kind(&self) -> RuntimeKind {
        RuntimeKind::AndroidArsc
    }
    fn detect(&self, b: &[u8]) -> bool {
        b.len() >= 12 && b[0] == 0x02 && b[1] == 0x00 && b[2] >= 12 && b[3] == 0x00
    }
    fn inspect(&self, b: &[u8]) -> Result<RuntimeInspection, LoaderError> {
        let info = parse_arsc(b)?;
        Ok(RuntimeInspection {
            kind: RuntimeKind::AndroidArsc,
            format_version: None,
            summary: format!(
                "ARSC: {} packages, {} strings",
                info.packages.len(),
                info.strings.len()
            ),
            entries: info.packages.iter().map(|p| p.name.clone()).collect(),
            symbols: Vec::new(),
            metadata: BTreeMap::from([
                ("packages".into(), info.packages.len().to_string()),
                ("strings".into(), info.strings.len().to_string()),
            ]),
            diagnostics: Vec::new(),
        })
    }
}

/// [`RuntimeEngine`] for Android `DEX`.
#[derive(Clone, Copy, Debug, Default)]
pub struct AndroidDexEngine;
impl RuntimeEngine for AndroidDexEngine {
    fn kind(&self) -> RuntimeKind {
        RuntimeKind::AndroidDex
    }
    fn detect(&self, b: &[u8]) -> bool {
        b.len() >= 8 && &b[..4] == b"dex\n" && b[7] == 0
    }
    fn inspect(&self, b: &[u8]) -> Result<RuntimeInspection, LoaderError> {
        let info = parse_dex(b)?;
        let symbols = info
            .methods
            .iter()
            .map(|m| RuntimeSymbol {
                name: format!("{}->{}({})", m.class_descriptor, m.name, m.shorty),
                address: None,
                size: 0,
                is_import: false,
                is_export: false,
            })
            .collect();
        Ok(RuntimeInspection {
            kind: RuntimeKind::AndroidDex,
            format_version: Some(info.header.version.clone()),
            summary: format!(
                "DEX {}: {} classes, {} methods, {} strings",
                info.header.version,
                info.classes.len(),
                info.methods.len(),
                info.strings.len()
            ),
            entries: info.classes.iter().map(|c| c.descriptor.clone()).collect(),
            symbols,
            metadata: BTreeMap::from([
                ("classes".into(), info.classes.len().to_string()),
                ("methods".into(), info.methods.len().to_string()),
                ("strings".into(), info.strings.len().to_string()),
            ]),
            diagnostics: Vec::new(),
        })
    }
}

/// [`RuntimeEngine`] for Android `APK`.
#[derive(Clone, Copy, Debug, Default)]
pub struct AndroidApkEngine;
impl RuntimeEngine for AndroidApkEngine {
    fn kind(&self) -> RuntimeKind {
        RuntimeKind::AndroidApk
    }
    fn detect(&self, b: &[u8]) -> bool {
        b.len() >= 4 && &b[..4] == b"PK\x03\x04"
    }
    fn inspect(&self, b: &[u8]) -> Result<RuntimeInspection, LoaderError> {
        let info = parse_apk(b)?;
        let mut metadata = BTreeMap::new();
        let _p = metadata.insert("has_manifest".into(), info.has_manifest.to_string());
        let _p = metadata.insert("dex_count".into(), info.dex_files.len().to_string());
        let _p = metadata.insert("native_libs".into(), info.native_libs.len().to_string());
        let _p = metadata.insert("signatures".into(), info.signatures.len().to_string());
        Ok(RuntimeInspection {
            kind: RuntimeKind::AndroidApk,
            format_version: None,
            summary: format!(
                "APK: {} entries, {} dex, {} .so, {} sig(s)",
                info.entries.len(),
                info.dex_files.len(),
                info.native_libs.len(),
                info.signatures.len()
            ),
            entries: info.entries,
            symbols: Vec::new(),
            metadata,
            diagnostics: info.diagnostics,
        })
    }
}

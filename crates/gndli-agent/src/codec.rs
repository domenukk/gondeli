//! Deterministic address, architecture, hexadecimal, and Base64 encoding/decoding helpers.

use gndli_core::{Address, AddressSpaceId, ArchId, Endianness};
use gndli_loader::{BinaryFormat, custom_arch_id_from_language};

use crate::error::AgentError;

/// Parse an unsigned 64-bit address offset from hexadecimal (`0x...`) or decimal text.
///
/// Also strips an optional leading `s<space_id>:` or `ram:` qualifier; use
/// [`parse_qualified_address`] to retain the address-space identifier.
pub fn parse_address(input: &str) -> Result<u64, AgentError> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err(AgentError::InvalidAddress(input.to_string()));
    }
    let offset_part = match trimmed.split_once(':') {
        Some((_prefix, rest)) => rest.trim(),
        None => trimmed,
    };
    if let Some(hex) = offset_part
        .strip_prefix("0x")
        .or_else(|| offset_part.strip_prefix("0X"))
    {
        if hex.is_empty() {
            return Err(AgentError::InvalidAddress(input.to_string()));
        }
        u64::from_str_radix(hex, 16).map_err(|_err| AgentError::InvalidAddress(input.to_string()))
    } else {
        offset_part
            .parse::<u64>()
            .map_err(|_err| AgentError::InvalidAddress(input.to_string()))
    }
}

/// Parse a space-qualified [`Address`] (`s<id>:<off>`, `ram:<off>`, or `<off>`).
pub fn parse_qualified_address(
    input: &str,
    default_space: AddressSpaceId,
) -> Result<Address, AgentError> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err(AgentError::InvalidAddress(input.to_string()));
    }
    if let Some((prefix, rest)) = trimmed.split_once(':') {
        let space = if prefix.eq_ignore_ascii_case("ram") {
            default_space
        } else if let Some(num) = prefix
            .strip_prefix('s')
            .or_else(|| prefix.strip_prefix('S'))
        {
            let id = num
                .parse::<u16>()
                .map_err(|_err| AgentError::InvalidAddress(input.to_string()))?;
            AddressSpaceId(id)
        } else {
            return Err(AgentError::InvalidAddress(input.to_string()));
        };
        let offset = parse_address(rest)?;
        Ok(Address::new(space, offset))
    } else {
        let offset = parse_address(trimmed)?;
        Ok(Address::new(default_space, offset))
    }
}

/// Format a `u64` offset as canonical lowercase hexadecimal (`0x...`).
#[must_use]
pub fn format_hex_addr(offset: u64) -> String {
    format!("0x{offset:x}")
}

/// Decode a hexadecimal string (optional `0x` prefix; ASCII whitespace ignored).
pub fn decode_hex(input: &str) -> Result<Vec<u8>, AgentError> {
    let trimmed = input.trim();
    let stripped = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    let mut digits = Vec::with_capacity(stripped.len());
    for b in stripped.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        let nibble = match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            b'A'..=b'F' => b - b'A' + 10,
            _ => {
                return Err(AgentError::InvalidHex(format!("unexpected byte 0x{b:02x}")));
            }
        };
        digits.push(nibble);
    }
    if digits.len() % 2 != 0 {
        return Err(AgentError::InvalidHex(format!(
            "odd number of hex digits ({})",
            digits.len()
        )));
    }
    let mut out = Vec::with_capacity(digits.len() / 2);
    for pair in digits.as_chunks::<2>().0 {
        out.push((pair[0] << 4) | pair[1]);
    }
    Ok(out)
}

/// Encode `bytes` as lowercase hexadecimal without a `0x` prefix.
#[must_use]
pub fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len().saturating_mul(2));
    for &b in bytes {
        out.push(HEX[usize::from(b >> 4)] as char);
        out.push(HEX[usize::from(b & 0x0f)] as char);
    }
    out
}

/// Decode an RFC 4648 standard or URL-safe Base64 string (ASCII whitespace ignored).
pub fn decode_base64(input: &str) -> Result<Vec<u8>, AgentError> {
    let mut clean = Vec::with_capacity(input.len());
    for b in input.bytes() {
        if !b.is_ascii_whitespace() {
            clean.push(b);
        }
    }
    if clean.is_empty() {
        return Ok(Vec::new());
    }
    if clean.len() % 4 == 1 {
        return Err(AgentError::InvalidBase64(
            "invalid base64 length (mod 4 == 1)".to_string(),
        ));
    }
    // Strip trailing '=' padding while validating count and placement.
    let mut pad = 0usize;
    while clean.last() == Some(&b'=') {
        clean.pop();
        pad += 1;
        if pad > 2 {
            return Err(AgentError::InvalidBase64(
                "too many padding '=' characters".to_string(),
            ));
        }
    }
    if pad > 0 && !(clean.len() + pad).is_multiple_of(4) {
        return Err(AgentError::InvalidBase64(
            "misaligned base64 padding".to_string(),
        ));
    }
    if clean.len() % 4 == 1 {
        return Err(AgentError::InvalidBase64(
            "truncated base64 quantum".to_string(),
        ));
    }

    let mut out = Vec::with_capacity((clean.len() * 3) / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for b in clean {
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' => {
                return Err(AgentError::InvalidBase64(
                    "unexpected '=' padding inside payload".to_string(),
                ));
            }
            _ => {
                return Err(AgentError::InvalidBase64(format!(
                    "unexpected byte 0x{b:02x}"
                )));
            }
        };
        buf = (buf << 6) | u32::from(val);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xff) as u8);
        }
    }
    Ok(out)
}

/// Encode `bytes` into canonical RFC 4648 standard Base64 with `=` padding.
#[must_use]
pub fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    let mut i = 0usize;
    while i + 3 <= bytes.len() {
        let n =
            (u32::from(bytes[i]) << 16) | (u32::from(bytes[i + 1]) << 8) | u32::from(bytes[i + 2]);
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        out.push(TABLE[(n & 0x3f) as usize] as char);
        i += 3;
    }
    let rem = bytes.len() - i;
    if rem == 1 {
        let n = u32::from(bytes[i]) << 16;
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push('=');
        out.push('=');
    } else if rem == 2 {
        let n = (u32::from(bytes[i]) << 16) | (u32::from(bytes[i + 1]) << 8);
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        out.push('=');
    }
    out
}

/// Parse a human-friendly architecture string into an [`ArchId`].
pub fn parse_arch(name: &str) -> Result<ArchId, AgentError> {
    let lower = name.trim().to_ascii_lowercase();
    match lower.as_str() {
        "x86" | "i386" | "i686" | "ia32" => Ok(ArchId::X86),
        "x86_64" | "x86-64" | "amd64" | "x64" => Ok(ArchId::X86_64),
        "arm" | "arm32" | "aarch32" => Ok(ArchId::Arm),
        "thumb" | "thumb2" | "cortex-m" | "cortex_m" => Ok(ArchId::Thumb),
        "aarch64" | "arm64" => Ok(ArchId::Aarch64),
        "riscv32" | "rv32" => Ok(ArchId::Riscv32),
        "riscv64" | "rv64" => Ok(ArchId::Riscv64),
        "mips" | "mips32" => Ok(ArchId::Mips32),
        "mips64" => Ok(ArchId::Mips64),
        other => {
            if let Some(id_str) = other.strip_prefix("custom:") {
                let id = id_str.parse::<u32>().map_err(|_err| {
                    AgentError::InvalidArgument(format!("unknown architecture `{name}`"))
                })?;
                Ok(ArchId::Custom(id))
            } else {
                Err(AgentError::InvalidArgument(format!(
                    "unknown architecture `{name}`"
                )))
            }
        }
    }
}

/// Parse an endianness label (`le`/`little`/`be`/`big`).
pub fn parse_endian(name: &str) -> Result<Endianness, AgentError> {
    match name.trim().to_ascii_lowercase().as_str() {
        "le" | "little" => Ok(Endianness::Little),
        "be" | "big" => Ok(Endianness::Big),
        _ => Err(AgentError::InvalidArgument(format!(
            "unknown endianness `{name}` (expected little|big)"
        ))),
    }
}

/// Canonical Ghidra SLEIGH language ID, compiler spec ID, and preferred `.gdt` archive filenames
/// selected for a `(BinaryFormat, ArchId, Endianness)` target.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LanguageSelection {
    /// Ghidra `.ldefs` language identifier (e.g. `"x86:LE:64:default"`).
    pub language_id: String,
    /// Optional compiler spec ID declared under `language_id` (e.g. `"gcc"`, `"windows"`).
    pub compiler_id: Option<String>,
    /// Ordered preferred `.gdt` type archive filenames (e.g. `["generic_clib_64.gdt"]`).
    pub preferred_archives: Vec<String>,
}

const KNOWN_CUSTOM_LANGUAGES: &[&str] = &[
    "PowerPC:BE:32:default",
    "PowerPC:LE:32:default",
    "PowerPC:BE:64:default",
    "PowerPC:LE:64:default",
    "sparc:BE:32:default",
    "sparc:BE:64:default",
    "Loongarch:LE:32:ilp32d",
    "Loongarch:LE:64:lp64d",
    "eBPF:LE:64:default",
    "eBPF:BE:64:default",
    "BPF:LE:32:default",
    "Hexagon:LE:32:default",
    "TI_MSP430:LE:16:default",
    "TI_MSP430X:LE:32:default",
    "avr8:LE:16:default",
    "avr32:BE:32:default",
    "Xtensa:LE:32:default",
    "Xtensa:BE:32:default",
    "68000:BE:32:default",
    "SuperH4:LE:32:default",
    "SuperH4:BE:32:default",
    "pa-risc:BE:32:default",
    "tricore:LE:32:default",
    "V850:LE:32:default",
    "NDS32:LE:32:default",
    "NDS32:BE:32:default",
    "z80:LE:16:default",
    "6502:LE:16:default",
];

/// Reverse-lookup a well-known Ghidra language ID from its deterministic `ArchId::Custom` hash.
#[must_use]
pub fn known_custom_language_id(id: u32) -> Option<&'static str> {
    let target = ArchId::Custom(id);
    KNOWN_CUSTOM_LANGUAGES
        .iter()
        .copied()
        .find(|lang| custom_arch_id_from_language(lang) == target)
}

/// Map `(ArchId, Endianness)` to its canonical Ghidra SLEIGH `(language_id, default_compiler)`.
pub fn infer_language_id(
    arch: ArchId,
    endian: Endianness,
) -> Result<(String, Option<&'static str>), AgentError> {
    let e = match endian {
        Endianness::Little => "LE",
        Endianness::Big => "BE",
    };
    match arch {
        ArchId::X86_64 => Ok((format!("x86:{e}:64:default"), Some("gcc"))),
        ArchId::X86 => Ok((format!("x86:{e}:32:default"), Some("gcc"))),
        ArchId::Aarch64 => Ok((format!("AARCH64:{e}:64:v8A"), Some("default"))),
        ArchId::Arm | ArchId::Thumb => Ok((format!("ARM:{e}:32:v8"), Some("default"))),
        ArchId::Riscv64 => Ok((format!("RISCV:{e}:64:default"), Some("gcc"))),
        ArchId::Riscv32 => Ok((format!("RISCV:{e}:32:default"), Some("gcc"))),
        ArchId::Mips32 => Ok((format!("MIPS:{e}:32:default"), Some("default"))),
        ArchId::Mips64 => Ok((format!("MIPS:{e}:64:default"), Some("default"))),
        ArchId::Custom(id) => {
            if let Some(lang) = known_custom_language_id(id) {
                let cc = if lang.starts_with("avr8:") {
                    Some("gcc")
                } else {
                    Some("default")
                };
                Ok((lang.to_string(), cc))
            } else {
                Err(AgentError::NoIsaLoaded(format!(
                    "no default SLEIGH language mapping for custom architecture {id}"
                )))
            }
        }
    }
}

/// Map `(BinaryFormat, ArchId, Endianness)` to its matching Ghidra SLEIGH language ID,
/// format-appropriate `.cspec` compiler ID, and preferred `.gdt` type archive filenames.
pub fn infer_language_id_for_format(
    format: BinaryFormat,
    arch: ArchId,
    endian: Endianness,
) -> Result<LanguageSelection, AgentError> {
    let (language_id, base_cc) = infer_language_id(arch, endian)?;
    let compiler_id = match (format, arch) {
        (BinaryFormat::Pe, ArchId::X86 | ArchId::X86_64 | ArchId::Aarch64 | ArchId::Arm) => {
            Some("windows")
        }
        (BinaryFormat::Pe, ArchId::Mips32 | ArchId::Mips64) => Some("windows"),
        (BinaryFormat::MachO, ArchId::X86 | ArchId::X86_64) => Some("gcc"),
        (BinaryFormat::MachO, ArchId::Custom(_)) if language_id.starts_with("PowerPC:") => {
            Some("macosx")
        }
        _ => base_cc,
    }
    .map(str::to_string);

    let is_64 = language_id.contains(":64:") || arch.default_pointer_bytes() == Some(8);
    let mut preferred_archives = Vec::new();
    match format {
        BinaryFormat::Pe => {
            preferred_archives.push(if is_64 {
                "windows_vs12_64.gdt".to_string()
            } else {
                "windows_vs12_32.gdt".to_string()
            });
        }
        BinaryFormat::MachO => {
            preferred_archives.push("mac_osx.gdt".to_string());
        }
        BinaryFormat::Elf => {
            preferred_archives.push(if is_64 {
                "generic_clib_64.gdt".to_string()
            } else {
                "generic_clib.gdt".to_string()
            });
        }
        BinaryFormat::Raw | BinaryFormat::Unknown => {}
    }

    Ok(LanguageSelection {
        language_id,
        compiler_id,
        preferred_archives,
    })
}

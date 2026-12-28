// SPDX-License-Identifier: MIT OR Apache-2.0
//! Canonical `#![no_std]` text codecs shared by every front end (CLI, agent, web, FFI).
//!
//! [`parse_arch`], [`parse_endian`], [`encode_hex`], and [`decode_hex`] accept the union of
//! the spellings historically understood by the individual front ends, so downstream crates
//! can delegate to these helpers without changing their accepted inputs.

use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::id::{ArchId, Endianness};

/// Lowercase hexadecimal digit alphabet.
const HEX_DIGITS: &[u8; 16] = b"0123456789abcdef";
/// Bits per hexadecimal digit.
const NIBBLE_BITS: u32 = 4;
/// Mask selecting the low nibble of a byte.
const LOW_NIBBLE: u8 = 0x0f;
/// Decimal value of hexadecimal digit `a`.
const HEX_ALPHA_BASE: u8 = 10;

// PUBLIC-SDK: canonical codec for the CLI/agent/web/FFI front ends to delegate to.
/// Typed failure from the canonical text codecs.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum CodecError {
    /// The architecture name is not recognized.
    #[error("unsupported architecture `{0}`")]
    UnknownArch(String),
    /// A `custom(<id>)` architecture carried a non-numeric identifier.
    #[error("invalid custom architecture id `{0}`")]
    InvalidCustomArch(String),
    /// The byte-order name is not recognized.
    #[error("expected `little` or `big`, got `{0}`")]
    UnknownEndian(String),
    /// A non-hexadecimal, non-whitespace byte was found.
    #[error("invalid hex byte 0x{0:02x}")]
    InvalidHexByte(u8),
    /// An odd number of hexadecimal digits was supplied.
    #[error("odd number of hex digits ({0})")]
    OddHexLength(usize),
    /// Decoding would exceed the caller-supplied output limit.
    #[error("decoded hex exceeds {max} bytes")]
    HexTooLarge {
        /// Maximum permitted decoded byte count.
        max: usize,
    },
}

// PUBLIC-SDK: canonical codec for the CLI/agent/web/FFI front ends to delegate to.
/// Parse an [`ArchId`] from a case-insensitive name.
///
/// Accepts `x86`/`i386`/`i686`/`ia32`, `x86_64`/`x86-64`/`amd64`/`x64`,
/// `arm`/`arm32`/`armv7`/`aarch32`/`a32`, `thumb`/`thumb2`/`t32`, `aarch64`/`arm64`/`a64`,
/// `riscv32`/`rv32`, `riscv64`/`rv64`, `mips32`/`mips`, `mips64`, and `custom(<u32>)`.
///
/// # Errors
///
/// Returns [`CodecError::UnknownArch`] or [`CodecError::InvalidCustomArch`].
pub fn parse_arch(raw: &str) -> Result<ArchId, CodecError> {
    let norm = raw.trim().to_ascii_lowercase();
    let arch = match norm.as_str() {
        "x86" | "i386" | "i686" | "ia32" => ArchId::X86,
        "x86_64" | "x86-64" | "amd64" | "x64" => ArchId::X86_64,
        "arm" | "arm32" | "armv7" | "aarch32" | "a32" => ArchId::Arm,
        "thumb" | "thumb2" | "t32" => ArchId::Thumb,
        "aarch64" | "arm64" | "a64" => ArchId::Aarch64,
        "riscv32" | "rv32" => ArchId::Riscv32,
        "riscv64" | "rv64" => ArchId::Riscv64,
        "mips32" | "mips" => ArchId::Mips32,
        "mips64" => ArchId::Mips64,
        _ => {
            let inner = norm
                .strip_prefix("custom(")
                .and_then(|s| s.strip_suffix(')'))
                .ok_or_else(|| CodecError::UnknownArch(raw.trim().to_string()))?;
            let id = inner
                .trim()
                .parse::<u32>()
                .map_err(|_parse| CodecError::InvalidCustomArch(inner.trim().to_string()))?;
            ArchId::Custom(id)
        }
    };
    Ok(arch)
}

// PUBLIC-SDK: canonical codec for the CLI/agent/web/FFI front ends to delegate to.
/// Parse an [`Endianness`] from a case-insensitive name (`le`/`little`/`little-endian`/
/// `little_endian` or `be`/`big`/`big-endian`/`big_endian`).
///
/// # Errors
///
/// Returns [`CodecError::UnknownEndian`] for any other spelling.
pub fn parse_endian(raw: &str) -> Result<Endianness, CodecError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "le" | "little" | "little-endian" | "little_endian" => Ok(Endianness::Little),
        "be" | "big" | "big-endian" | "big_endian" => Ok(Endianness::Big),
        _ => Err(CodecError::UnknownEndian(raw.trim().to_string())),
    }
}

// PUBLIC-SDK: canonical codec for the CLI/agent/web/FFI front ends to delegate to.
/// Encode `bytes` as lowercase hexadecimal without a `0x` prefix.
#[must_use]
pub fn encode_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().saturating_mul(2));
    for &b in bytes {
        out.push(char::from(HEX_DIGITS[usize::from(b >> NIBBLE_BITS)]));
        out.push(char::from(HEX_DIGITS[usize::from(b & LOW_NIBBLE)]));
    }
    out
}

// PUBLIC-SDK: canonical codec for the CLI/agent/web/FFI front ends to delegate to.
/// Decode a hexadecimal string (optional leading `0x`/`0X`; ASCII whitespace ignored).
///
/// # Errors
///
/// Returns [`CodecError::InvalidHexByte`] or [`CodecError::OddHexLength`].
pub fn decode_hex(input: &str) -> Result<Vec<u8>, CodecError> {
    decode_hex_bounded(input, usize::MAX)
}

// PUBLIC-SDK: canonical codec for the CLI/agent/web/FFI front ends to delegate to.
/// Like [`decode_hex`], but fails with [`CodecError::HexTooLarge`] once the decoded output
/// would exceed `max_bytes`.
///
/// # Errors
///
/// Returns [`CodecError::InvalidHexByte`], [`CodecError::OddHexLength`], or
/// [`CodecError::HexTooLarge`].
pub fn decode_hex_bounded(input: &str, max_bytes: usize) -> Result<Vec<u8>, CodecError> {
    let trimmed = input.trim();
    let body = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    let mut out = Vec::with_capacity((body.len() / 2).min(max_bytes));
    let mut high: Option<u8> = None;
    let mut digits = 0usize;
    for byte in body.bytes() {
        if byte.is_ascii_whitespace() {
            continue;
        }
        let nibble = match byte {
            b'0'..=b'9' => byte - b'0',
            b'a'..=b'f' => byte - b'a' + HEX_ALPHA_BASE,
            b'A'..=b'F' => byte - b'A' + HEX_ALPHA_BASE,
            other => return Err(CodecError::InvalidHexByte(other)),
        };
        digits += 1;
        match high.take() {
            None => high = Some(nibble),
            Some(hi) => {
                if out.len() >= max_bytes {
                    return Err(CodecError::HexTooLarge { max: max_bytes });
                }
                out.push((hi << NIBBLE_BITS) | nibble);
            }
        }
    }
    if high.is_some() {
        return Err(CodecError::OddHexLength(digits));
    }
    Ok(out)
}

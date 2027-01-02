//! Strongly-typed `serde` parser for Yosys `write_json` netlists.
//!
//! Avoids untyped `serde_json::Value` / `Map` and stores collections in `BTreeMap` for
//! strictly deterministic iteration order.

#![forbid(unsafe_code)]

use core::fmt;
use std::collections::BTreeMap;

use serde::de::{self, Deserializer, Visitor};
use serde::ser::Serializer;
use serde::{Deserialize, Serialize};

use super::FpgaError;

const BITS_PER_HEX_DIGIT: usize = 4;

/// Top-level Yosys `write_json` document.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct YosysNetlist {
    /// Optional generator string emitted by Yosys.
    #[serde(default)]
    pub creator: String,
    /// Modules indexed by name in deterministic order.
    #[serde(default)]
    pub modules: BTreeMap<String, YosysModule>,
}

impl YosysNetlist {
    /// Deserialize a Yosys JSON netlist from a UTF-8 string slice.
    pub fn from_json_str(json: &str) -> Result<Self, FpgaError> {
        serde_json::from_str(json).map_err(|err| FpgaError::JsonParse(err.to_string()))
    }

    /// Deserialize a Yosys JSON netlist from raw UTF-8 bytes.
    pub fn from_json_slice(bytes: &[u8]) -> Result<Self, FpgaError> {
        serde_json::from_slice(bytes).map_err(|err| FpgaError::JsonParse(err.to_string()))
    }

    /// Look up a module by exact name.
    pub fn module(&self, name: &str) -> Result<&YosysModule, FpgaError> {
        self.modules
            .get(name)
            .ok_or_else(|| FpgaError::MissingModule(name.to_string()))
    }

    /// Return the first module whose `attributes["top"]` evaluates to `1` (or the sole module
    /// when a netlist contains exactly one module and no explicit `top` attribute).
    pub fn top_module(&self) -> Result<(&str, &YosysModule), FpgaError> {
        for (name, module) in &self.modules {
            if let Some(top_attr) = module.attributes.get("top")
                && is_truthy_param(top_attr)
            {
                return Ok((name.as_str(), module));
            }
        }
        if self.modules.len() == 1
            && let Some((name, module)) = self.modules.iter().next()
        {
            return Ok((name.as_str(), module));
        }
        Err(FpgaError::NoTopModule)
    }
}

/// Single RTLIL module inside a [`YosysNetlist`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct YosysModule {
    /// Optional module-level attributes (such as `top` or `hdlname`).
    #[serde(default)]
    pub attributes: BTreeMap<String, YosysParam>,
    /// Optional default module parameters.
    #[serde(default)]
    pub parameter_default_values: BTreeMap<String, YosysParam>,
    /// Top-level ports indexed by name.
    #[serde(default)]
    pub ports: BTreeMap<String, YosysPort>,
    /// Cell instances indexed by instance name.
    #[serde(default)]
    pub cells: BTreeMap<String, YosysCell>,
    /// Named nets/buses indexed by name.
    #[serde(default)]
    pub netnames: BTreeMap<String, YosysNetname>,
}

/// Direction of a [`YosysPort`] or cell port pin.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum YosysPortDir {
    /// Signal driven externally into the module or cell.
    Input,
    /// Signal driven by the module or cell.
    Output,
    /// Bidirectional (typically tristate / open-drain) port.
    Inout,
}

/// Module-level port declaration.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct YosysPort {
    /// Port direction.
    pub direction: YosysPortDir,
    /// Bit connections ordered LSB-first.
    #[serde(default)]
    pub bits: Vec<YosysBit>,
    /// Optional starting index offset.
    #[serde(default)]
    pub offset: i64,
    /// Optional sign flag (`1` for signed).
    #[serde(default)]
    pub signed: u8,
}

/// Single primitive or submodule cell instance.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct YosysCell {
    /// Whether the instance name is hidden (`1`) or user-visible (`0`).
    #[serde(default)]
    pub hide_name: u8,
    /// Yosys cell type identifier (for example `"LUT4"`, `"DP16KD"`, `"$_TBUF_"`).
    #[serde(rename = "type")]
    pub cell_type: String,
    /// Parameter key/value pairs.
    #[serde(default)]
    pub parameters: BTreeMap<String, YosysParam>,
    /// Optional cell attributes.
    #[serde(default)]
    pub attributes: BTreeMap<String, YosysParam>,
    /// Optional per-port directions.
    #[serde(default)]
    pub port_directions: BTreeMap<String, YosysPortDir>,
    /// Port pin connections ordered LSB-first.
    #[serde(default)]
    pub connections: BTreeMap<String, Vec<YosysBit>>,
}

/// Named signal or vector mapped onto net bits.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct YosysNetname {
    /// Whether the net name is synthetic/hidden (`1`) or user-visible (`0`).
    #[serde(default)]
    pub hide_name: u8,
    /// Signal bits ordered LSB-first.
    #[serde(default)]
    pub bits: Vec<YosysBit>,
    /// Optional starting index offset.
    #[serde(default)]
    pub offset: i64,
    /// Optional sign flag (`1` for signed).
    #[serde(default)]
    pub signed: u8,
    /// Optional net attributes.
    #[serde(default)]
    pub attributes: BTreeMap<String, YosysParam>,
}

/// Single-bit connection value in Yosys JSON (`"0"`, `"1"`, `"x"`, `"z"`, or integer net ID).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum YosysBit {
    /// Constant logic low (`"0"`).
    Zero,
    /// Constant logic high (`"1"`).
    One,
    /// Unknown / don't-care (`"x"`).
    X,
    /// High-impedance (`"z"`).
    Z,
    /// Net identifier (Yosys assigns integers `>= 2`).
    Net(u32),
}

impl Serialize for YosysBit {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Zero => serializer.serialize_str("0"),
            Self::One => serializer.serialize_str("1"),
            Self::X => serializer.serialize_str("x"),
            Self::Z => serializer.serialize_str("z"),
            Self::Net(id) => serializer.serialize_u32(*id),
        }
    }
}

impl<'de> Deserialize<'de> for YosysBit {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct BitVisitor;

        impl Visitor<'_> for BitVisitor {
            type Value = YosysBit;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(r#"a non-negative integer net ID or one of "0", "1", "x", "z""#)
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
                u32::try_from(v)
                    .map(YosysBit::Net)
                    .map_err(|_| E::custom(format!("net ID {v} exceeds u32::MAX")))
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                match v {
                    "0" => Ok(YosysBit::Zero),
                    "1" => Ok(YosysBit::One),
                    "x" | "X" => Ok(YosysBit::X),
                    "z" | "Z" => Ok(YosysBit::Z),
                    other => Err(E::custom(format!("unexpected yosys bit string `{other}`"))),
                }
            }
        }

        deserializer.deserialize_any(BitVisitor)
    }
}

/// Strongly-typed Yosys parameter or attribute value (string or integer).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum YosysParam {
    /// String parameter (either literal text, a binary/hex bitstring, or space-escaped text).
    Str(String),
    /// Unsigned integer parameter.
    Uint(u64),
    /// Signed integer parameter.
    Int(i64),
}

impl YosysParam {
    /// Return the parameter as a raw string slice if it was encoded as a JSON string.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            Self::Uint(_) | Self::Int(_) => None,
        }
    }

    /// Return the trimmed string representation if this parameter is a JSON string.
    ///
    /// Yosys escapes literal strings that consist solely of `[01xz ]` by appending a trailing
    /// space (for example `"1 "` for `"1"`). Trimming removes that suffix.
    #[must_use]
    pub fn as_trimmed_str(&self) -> Option<&str> {
        self.as_str().map(str::trim)
    }
}

/// Decode a Yosys parameter into a `u64`.
///
/// Accepts unsigned integers, Yosys MSB-first binary strings (`"00001001"`), `"0b..."` binary
/// strings, `"0x..."` hex strings, Verilog-sized literals (`"16'h1234"`, `"4'b1010"`), decimal
/// strings, and trailing-space-escaped strings (`"1 "` -> `1`). Unknown bits (`x`/`z`) map to `0`.
pub fn parse_yosys_param_u64(param: &YosysParam) -> Result<u64, FpgaError> {
    match param {
        YosysParam::Uint(v) => Ok(*v),
        YosysParam::Int(v) => u64::try_from(*v).map_err(|_| FpgaError::InvalidParam {
            cell: String::new(),
            param: String::new(),
            detail: format!("negative integer parameter {v}"),
        }),
        YosysParam::Str(raw) => parse_str_u64(raw),
    }
}

/// Decode a Yosys parameter into an LSB-first bit vector of exact length `width`.
///
/// Supports binary strings (`"00001001"`), `"0b..."`, `"0x..."`, Verilog literals (`"320'h..."`),
/// trimmed strings (`"1 "`), and integers. Unknown bits (`x`/`z`) become `false`. Higher bits
/// beyond `width` are discarded; missing upper bits are zero-filled.
// PUBLIC-SDK: exported by `gndli_system::fpga` for netlist parameter inspection.
pub fn parse_yosys_param_bits(param: &YosysParam, width: usize) -> Result<Vec<bool>, FpgaError> {
    let mut bits = vec![false; width];
    match param {
        YosysParam::Uint(v) => {
            for (idx, slot) in bits.iter_mut().enumerate().take(u64::BITS as usize) {
                *slot = ((*v >> idx) & 1) != 0;
            }
            Ok(bits)
        }
        YosysParam::Int(v) => {
            let raw = *v as u64;
            for (idx, slot) in bits.iter_mut().enumerate().take(u64::BITS as usize) {
                *slot = ((raw >> idx) & 1) != 0;
            }
            Ok(bits)
        }
        YosysParam::Str(raw) => {
            fill_bits_from_str(raw, &mut bits)?;
            Ok(bits)
        }
    }
}

pub(crate) fn is_truthy_param(param: &YosysParam) -> bool {
    match parse_yosys_param_u64(param) {
        Ok(v) => v != 0,
        Err(_err) => false,
    }
}

fn strip_verilog_radix(trimmed: &str) -> Option<(u8, &str)> {
    let quote = trimmed.find('\'')?;
    let rest = &trimmed[quote + 1..];
    let rest = rest
        .strip_prefix('s')
        .or_else(|| rest.strip_prefix('S'))
        .unwrap_or(rest);
    let (radix_ch, digits) = rest.split_at_checked(1)?;
    let radix = match radix_ch {
        "b" | "B" => b'b',
        "h" | "H" => b'h',
        "d" | "D" => b'd',
        _ => return None,
    };
    Some((radix, digits))
}

fn parse_str_u64(raw: &str) -> Result<u64, FpgaError> {
    let s = raw.trim();
    if s.is_empty() {
        return Err(param_err("empty parameter string"));
    }
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        return parse_hex_u64(hex);
    }
    if let Some(bin) = s.strip_prefix("0b").or_else(|| s.strip_prefix("0B")) {
        return parse_bin_u64(bin);
    }
    if let Some((radix, digits)) = strip_verilog_radix(s) {
        return match radix {
            b'b' => parse_bin_u64(digits),
            b'h' => parse_hex_u64(digits),
            b'd' => digits
                .replace('_', "")
                .parse::<u64>()
                .map_err(|err| param_err(format!("invalid decimal literal `{s}`: {err}"))),
            _ => Err(param_err(format!("unsupported radix in `{s}`"))),
        };
    }
    if s.bytes()
        .all(|b| matches!(b, b'0' | b'1' | b'x' | b'X' | b'z' | b'Z' | b'_'))
    {
        return parse_bin_u64(s);
    }
    s.replace('_', "")
        .parse::<u64>()
        .map_err(|err| param_err(format!("cannot parse `{s}` as u64: {err}")))
}

fn parse_bin_u64(digits: &str) -> Result<u64, FpgaError> {
    let mut acc = 0u64;
    let mut seen = false;
    for byte in digits.bytes() {
        if byte == b'_' {
            continue;
        }
        seen = true;
        let bit = match byte {
            b'0' | b'x' | b'X' | b'z' | b'Z' => 0u64,
            b'1' => 1u64,
            other => {
                return Err(param_err(format!(
                    "invalid binary digit `{}` in `{digits}`",
                    other as char
                )));
            }
        };
        acc = (acc << 1) | bit;
    }
    if !seen {
        return Err(param_err(format!("empty binary literal `{digits}`")));
    }
    Ok(acc)
}

fn parse_hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(10 + (byte - b'a')),
        b'A'..=b'F' => Some(10 + (byte - b'A')),
        b'x' | b'X' | b'z' | b'Z' => Some(0),
        _ => None,
    }
}

fn parse_hex_u64(digits: &str) -> Result<u64, FpgaError> {
    let mut acc = 0u64;
    let mut seen = false;
    for byte in digits.bytes() {
        if byte == b'_' {
            continue;
        }
        seen = true;
        let nib = parse_hex_nibble(byte).ok_or_else(|| {
            param_err(format!(
                "invalid hex digit `{}` in `{digits}`",
                byte as char
            ))
        })?;
        acc = (acc << BITS_PER_HEX_DIGIT) | u64::from(nib);
    }
    if !seen {
        return Err(param_err(format!("empty hex literal `{digits}`")));
    }
    Ok(acc)
}

fn fill_bits_from_str(raw: &str, out: &mut [bool]) -> Result<(), FpgaError> {
    let s = raw.trim();
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        return fill_hex_bits(hex, out);
    }
    if let Some(bin) = s.strip_prefix("0b").or_else(|| s.strip_prefix("0B")) {
        return fill_bin_bits(bin, out);
    }
    if let Some((radix, digits)) = strip_verilog_radix(s) {
        return match radix {
            b'b' => fill_bin_bits(digits, out),
            b'h' => fill_hex_bits(digits, out),
            b'd' => {
                let v = digits
                    .replace('_', "")
                    .parse::<u64>()
                    .map_err(|err| param_err(format!("invalid decimal literal `{s}`: {err}")))?;
                for (idx, slot) in out.iter_mut().enumerate().take(u64::BITS as usize) {
                    *slot = ((v >> idx) & 1) != 0;
                }
                Ok(())
            }
            _ => Err(param_err(format!("unsupported radix in `{s}`"))),
        };
    }
    if !s.is_empty()
        && s.bytes()
            .all(|b| matches!(b, b'0' | b'1' | b'x' | b'X' | b'z' | b'Z' | b'_'))
    {
        return fill_bin_bits(s, out);
    }
    let v = s
        .replace('_', "")
        .parse::<u64>()
        .map_err(|err| param_err(format!("cannot parse `{s}` as bitstring: {err}")))?;
    for (idx, slot) in out.iter_mut().enumerate().take(u64::BITS as usize) {
        *slot = ((v >> idx) & 1) != 0;
    }
    Ok(())
}

fn fill_bin_bits(digits: &str, out: &mut [bool]) -> Result<(), FpgaError> {
    let mut bit_idx = 0usize;
    let mut seen = false;
    for byte in digits.bytes().rev() {
        if byte == b'_' {
            continue;
        }
        seen = true;
        let val = match byte {
            b'0' | b'x' | b'X' | b'z' | b'Z' => false,
            b'1' => true,
            other => {
                return Err(param_err(format!(
                    "invalid binary digit `{}` in `{digits}`",
                    other as char
                )));
            }
        };
        if let Some(slot) = out.get_mut(bit_idx) {
            *slot = val;
        }
        bit_idx = bit_idx.saturating_add(1);
    }
    if !seen {
        return Err(param_err(format!("empty binary literal `{digits}`")));
    }
    Ok(())
}

fn fill_hex_bits(digits: &str, out: &mut [bool]) -> Result<(), FpgaError> {
    let mut bit_idx = 0usize;
    let mut seen = false;
    for byte in digits.bytes().rev() {
        if byte == b'_' {
            continue;
        }
        seen = true;
        let nib = parse_hex_nibble(byte).ok_or_else(|| {
            param_err(format!(
                "invalid hex digit `{}` in `{digits}`",
                byte as char
            ))
        })?;
        for sub in 0..BITS_PER_HEX_DIGIT {
            if let Some(slot) = out.get_mut(bit_idx + sub) {
                *slot = ((nib >> sub) & 1) != 0;
            }
        }
        bit_idx = bit_idx.saturating_add(BITS_PER_HEX_DIGIT);
    }
    if !seen {
        return Err(param_err(format!("empty hex literal `{digits}`")));
    }
    Ok(())
}

/// Fast zero-allocation parser for one 320-bit `DP16KD` `INITVAL_XX` parameter into 32 9-bit words.
///
/// Each 320-bit row stores 16 twenty-bit groups; bits `[17:0]` of group `g` hold two 9-bit words
/// (`out[2*g] = group[8:0]`, `out[2*g + 1] = group[17:9]`), while bits `[19:18]` are padding.
pub(crate) fn parse_dp16kd_init_row(
    param: &YosysParam,
    out: &mut [u16; 32],
) -> Result<(), FpgaError> {
    out.fill(0);
    let mut bits = [false; 320];
    match param {
        YosysParam::Str(raw) => fill_bits_from_str(raw, &mut bits)?,
        YosysParam::Uint(v) => {
            for (idx, slot) in bits.iter_mut().enumerate().take(u64::BITS as usize) {
                *slot = ((*v >> idx) & 1) != 0;
            }
        }
        YosysParam::Int(v) => {
            let raw = *v as u64;
            for (idx, slot) in bits.iter_mut().enumerate().take(u64::BITS as usize) {
                *slot = ((raw >> idx) & 1) != 0;
            }
        }
    }
    for group in 0..16usize {
        let base = group * 20;
        let mut lo = 0u16;
        let mut hi = 0u16;
        for b in 0..9usize {
            if bits[base + b] {
                lo |= 1u16 << b;
            }
            if bits[base + 9 + b] {
                hi |= 1u16 << b;
            }
        }
        out[group * 2] = lo;
        out[group * 2 + 1] = hi;
    }
    Ok(())
}

fn param_err(detail: impl Into<String>) -> FpgaError {
    FpgaError::InvalidParam {
        cell: String::new(),
        param: String::new(),
        detail: detail.into(),
    }
}

//! Clean-room bounded zlib inflation and `PackedDecode` streaming wire reader for `.sla` v4.
//!
//! Wire format:
//! - 4-byte magic: `b"sla\x04"` (version 4).
//! - Zlib-compressed stream inflated with a strict upper bound (`MAX_SLA_UNCOMPRESSED = 64 MiB`).
//! - Packed record bytes:
//!   - `0x40` (`01xiiiii`): element start
//!   - `0x80` (`10xiiiii`): element end
//!   - `0xc0` (`11xiiiii`): attribute
//!   - `0x20` (`x`): followed by one extension byte `1iiiiiii` appending 7 low ID bits.
//! - Attribute type byte `ttttllll` (`tttt` = type code `1..=7`, `llll` = length/flag code).

use std::io::Read;

use flate2::read::ZlibDecoder;

use crate::error::SleighError;

/// Four-byte file header identifying a Ghidra `.sla` version 4 binary specification.
pub const SLA_V4_MAGIC: &[u8; 4] = b"sla\x04";

/// Maximum accepted uncompressed `.sla` payload size (64 MiB zlib-bomb guard).
pub const MAX_SLA_UNCOMPRESSED: u64 = 64 * 1024 * 1024;

/// Maximum element nesting depth allowed while decoding a `.sla` v4 stream.
pub const MAX_SLA_DEPTH: usize = 256;

/// Record kind bits (`byte & 0xc0`).
pub(crate) const REC_OPEN: u8 = 0x40;
pub(crate) const REC_CLOSE: u8 = 0x80;
pub(crate) const REC_ATTR: u8 = 0xc0;

// ---- Numeric attribute wire IDs (`FORMAT_SCOPE = 1`, IDs 2..=55) ----
pub(crate) const ATTR_VAL: u16 = 2;
pub(crate) const ATTR_ID: u16 = 3;
pub(crate) const ATTR_SPACE: u16 = 4;
pub(crate) const ATTR_S: u16 = 5;
pub(crate) const ATTR_OFF: u16 = 6;
pub(crate) const ATTR_CODE: u16 = 7;
pub(crate) const ATTR_MASK: u16 = 8;
pub(crate) const ATTR_INDEX: u16 = 9;
pub(crate) const ATTR_NONZERO: u16 = 10;
pub(crate) const ATTR_PIECE: u16 = 11;
pub(crate) const ATTR_NAME: u16 = 12;
pub(crate) const ATTR_SCOPE: u16 = 13;
pub(crate) const ATTR_STARTBIT: u16 = 14;
pub(crate) const ATTR_SIZE: u16 = 15;
pub(crate) const ATTR_TABLE: u16 = 16;
pub(crate) const ATTR_CT: u16 = 17;
pub(crate) const ATTR_MINLEN: u16 = 18;
pub(crate) const ATTR_BASE: u16 = 19;
pub(crate) const ATTR_NUMBER: u16 = 20;
pub(crate) const ATTR_CONTEXT: u16 = 21;
pub(crate) const ATTR_PARENT: u16 = 22;
pub(crate) const ATTR_SUBSYM: u16 = 23;
pub(crate) const ATTR_LENGTH: u16 = 26;
pub(crate) const ATTR_FIRST: u16 = 27;
pub(crate) const ATTR_PLUS: u16 = 28;
pub(crate) const ATTR_SHIFT: u16 = 29;
pub(crate) const ATTR_ENDBIT: u16 = 30;
pub(crate) const ATTR_SIGNBIT: u16 = 31;
pub(crate) const ATTR_ENDBYTE: u16 = 32;
pub(crate) const ATTR_STARTBYTE: u16 = 33;
pub(crate) const ATTR_VERSION: u16 = 34;
pub(crate) const ATTR_BIGENDIAN: u16 = 35;
pub(crate) const ATTR_ALIGN: u16 = 36;
pub(crate) const ATTR_UNIQBASE: u16 = 37;
pub(crate) const ATTR_MAXDELAY: u16 = 38;
pub(crate) const ATTR_UNIQMASK: u16 = 39;
pub(crate) const ATTR_NUMSECTIONS: u16 = 40;
pub(crate) const ATTR_DEFAULTSPACE: u16 = 41;
pub(crate) const ATTR_DELAY: u16 = 42;
pub(crate) const ATTR_WORDSIZE: u16 = 43;
pub(crate) const ATTR_PHYSICAL: u16 = 44;
pub(crate) const ATTR_SYMBOLSIZE: u16 = 46;
pub(crate) const ATTR_VARNODE: u16 = 47;
pub(crate) const ATTR_LOW: u16 = 48;
pub(crate) const ATTR_HIGH: u16 = 49;
pub(crate) const ATTR_FLOW: u16 = 50;
pub(crate) const ATTR_I: u16 = 52;
pub(crate) const ATTR_NUMCT: u16 = 53;
pub(crate) const ATTR_SECTION: u16 = 54;
pub(crate) const ATTR_LABELS: u16 = 55;

// ---- Numeric element wire IDs (`FORMAT_SCOPE = 1`, IDs 1..=88) ----
pub(crate) const ELEM_CONST_REAL: u16 = 1;
pub(crate) const ELEM_VARNODE_TPL: u16 = 2;
pub(crate) const ELEM_CONST_SPACEID: u16 = 3;
pub(crate) const ELEM_CONST_HANDLE: u16 = 4;
pub(crate) const ELEM_OP_TPL: u16 = 5;
pub(crate) const ELEM_MASK_WORD: u16 = 6;
pub(crate) const ELEM_PAT_BLOCK: u16 = 7;
pub(crate) const ELEM_PRINT: u16 = 8;
pub(crate) const ELEM_PAIR: u16 = 9;
pub(crate) const ELEM_CONTEXT_PAT: u16 = 10;
pub(crate) const ELEM_NULL: u16 = 11;
pub(crate) const ELEM_OPERAND_EXP: u16 = 12;
pub(crate) const ELEM_OPERAND_SYM: u16 = 13;
pub(crate) const ELEM_OPERAND_SYM_HEAD: u16 = 14;
pub(crate) const ELEM_OPER: u16 = 15;
pub(crate) const ELEM_DECISION: u16 = 16;
pub(crate) const ELEM_OPPRINT: u16 = 17;
pub(crate) const ELEM_INSTRUCT_PAT: u16 = 18;
pub(crate) const ELEM_COMBINE_PAT: u16 = 19;
pub(crate) const ELEM_CONSTRUCTOR: u16 = 20;
pub(crate) const ELEM_CONSTRUCT_TPL: u16 = 21;
pub(crate) const ELEM_SCOPE: u16 = 22;
pub(crate) const ELEM_VARNODE_SYM: u16 = 23;
pub(crate) const ELEM_VARNODE_SYM_HEAD: u16 = 24;
pub(crate) const ELEM_USEROP: u16 = 25;
pub(crate) const ELEM_USEROP_HEAD: u16 = 26;
pub(crate) const ELEM_TOKENFIELD: u16 = 27;
pub(crate) const ELEM_VAR: u16 = 28;
pub(crate) const ELEM_CONTEXTFIELD: u16 = 29;
pub(crate) const ELEM_HANDLE_TPL: u16 = 30;
pub(crate) const ELEM_CONST_RELATIVE: u16 = 31;
pub(crate) const ELEM_CONTEXT_OP: u16 = 32;
pub(crate) const ELEM_SLEIGH: u16 = 33;
pub(crate) const ELEM_SPACES: u16 = 34;
pub(crate) const ELEM_SOURCEFILES: u16 = 35;
pub(crate) const ELEM_SPACE: u16 = 37;
pub(crate) const ELEM_SYMBOL_TABLE: u16 = 38;
pub(crate) const ELEM_VALUE_SYM: u16 = 39;
pub(crate) const ELEM_VALUE_SYM_HEAD: u16 = 40;
pub(crate) const ELEM_CONTEXT_SYM: u16 = 41;
pub(crate) const ELEM_CONTEXT_SYM_HEAD: u16 = 42;
pub(crate) const ELEM_END_SYM: u16 = 43;
pub(crate) const ELEM_END_SYM_HEAD: u16 = 44;
pub(crate) const ELEM_SPACE_OTHER: u16 = 45;
pub(crate) const ELEM_SPACE_UNIQUE: u16 = 46;
pub(crate) const ELEM_AND_EXP: u16 = 47;
pub(crate) const ELEM_DIV_EXP: u16 = 48;
pub(crate) const ELEM_LSHIFT_EXP: u16 = 49;
pub(crate) const ELEM_MINUS_EXP: u16 = 50;
pub(crate) const ELEM_MULT_EXP: u16 = 51;
pub(crate) const ELEM_NOT_EXP: u16 = 52;
pub(crate) const ELEM_OR_EXP: u16 = 53;
pub(crate) const ELEM_PLUS_EXP: u16 = 54;
pub(crate) const ELEM_RSHIFT_EXP: u16 = 55;
pub(crate) const ELEM_SUB_EXP: u16 = 56;
pub(crate) const ELEM_XOR_EXP: u16 = 57;
pub(crate) const ELEM_INTB: u16 = 58;
pub(crate) const ELEM_END_EXP: u16 = 59;
pub(crate) const ELEM_NEXT2_EXP: u16 = 60;
pub(crate) const ELEM_START_EXP: u16 = 61;
pub(crate) const ELEM_EPSILON_SYM: u16 = 62;
pub(crate) const ELEM_EPSILON_SYM_HEAD: u16 = 63;
pub(crate) const ELEM_NAME_SYM: u16 = 64;
pub(crate) const ELEM_NAME_SYM_HEAD: u16 = 65;
pub(crate) const ELEM_NAMETAB: u16 = 66;
pub(crate) const ELEM_NEXT2_SYM: u16 = 67;
pub(crate) const ELEM_NEXT2_SYM_HEAD: u16 = 68;
pub(crate) const ELEM_START_SYM: u16 = 69;
pub(crate) const ELEM_START_SYM_HEAD: u16 = 70;
pub(crate) const ELEM_SUBTABLE_SYM: u16 = 71;
pub(crate) const ELEM_SUBTABLE_SYM_HEAD: u16 = 72;
pub(crate) const ELEM_VALUEMAP_SYM: u16 = 73;
pub(crate) const ELEM_VALUEMAP_SYM_HEAD: u16 = 74;
pub(crate) const ELEM_VALUETAB: u16 = 75;
pub(crate) const ELEM_VARLIST_SYM: u16 = 76;
pub(crate) const ELEM_VARLIST_SYM_HEAD: u16 = 77;
pub(crate) const ELEM_OR_PAT: u16 = 78;
pub(crate) const ELEM_COMMIT: u16 = 79;
pub(crate) const ELEM_CONST_START: u16 = 80;
pub(crate) const ELEM_CONST_NEXT: u16 = 81;
pub(crate) const ELEM_CONST_NEXT2: u16 = 82;
pub(crate) const ELEM_CONST_CURSPACE: u16 = 83;
pub(crate) const ELEM_CONST_CURSPACE_SIZE: u16 = 84;
pub(crate) const ELEM_CONST_FLOWREF: u16 = 85;
pub(crate) const ELEM_CONST_FLOWREF_SIZE: u16 = 86;
pub(crate) const ELEM_CONST_FLOWDEST: u16 = 87;
pub(crate) const ELEM_CONST_FLOWDEST_SIZE: u16 = 88;

/// Typed attribute value decoded from a `PackedDecode` stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PackedValue<'a> {
    Bool(bool),
    Signed(i64),
    Unsigned(u64),
    Space(u32),
    SpecialSpace(u8),
    Str(&'a str),
}

impl<'a> PackedValue<'a> {
    pub(crate) fn as_bool(self) -> Result<bool, SleighError> {
        match self {
            Self::Bool(b) => Ok(b),
            other => Err(SleighError::SlaFormat(format!(
                "expected bool attribute, got {other:?}"
            ))),
        }
    }

    pub(crate) fn as_i64(self) -> Result<i64, SleighError> {
        match self {
            Self::Signed(v) => Ok(v),
            Self::Unsigned(v) => i64::try_from(v).map_err(|_err| {
                SleighError::SlaFormat(format!("unsigned attribute {v} overflows i64"))
            }),
            other => Err(SleighError::SlaFormat(format!(
                "expected signed integer attribute, got {other:?}"
            ))),
        }
    }

    pub(crate) fn as_i32(self) -> Result<i32, SleighError> {
        let v = self.as_i64()?;
        i32::try_from(v)
            .map_err(|_err| SleighError::SlaFormat(format!("integer attribute {v} overflows i32")))
    }

    pub(crate) fn as_u64(self) -> Result<u64, SleighError> {
        match self {
            Self::Unsigned(v) => Ok(v),
            Self::Signed(v) if v >= 0 => Ok(v as u64),
            Self::Space(s) => Ok(u64::from(s)),
            other => Err(SleighError::SlaFormat(format!(
                "expected unsigned integer attribute, got {other:?}"
            ))),
        }
    }

    pub(crate) fn as_u32(self) -> Result<u32, SleighError> {
        let v = self.as_u64()?;
        u32::try_from(v)
            .map_err(|_err| SleighError::SlaFormat(format!("integer attribute {v} overflows u32")))
    }

    pub(crate) fn as_space(self) -> Result<u32, SleighError> {
        match self {
            Self::Space(s) => Ok(s),
            other => Err(SleighError::SlaFormat(format!(
                "expected space attribute, got {other:?}"
            ))),
        }
    }

    pub(crate) fn as_str(self) -> Result<&'a str, SleighError> {
        match self {
            Self::Str(s) => Ok(s),
            other => Err(SleighError::SlaFormat(format!(
                "expected string attribute, got {other:?}"
            ))),
        }
    }
}

/// Validate the `b"sla\x04"` header and inflate the zlib payload with a strict 64 MiB cap.
pub(crate) fn inflate_sla_v4(bytes: &[u8]) -> Result<Vec<u8>, SleighError> {
    if bytes.len() < 4 || &bytes[..4] != SLA_V4_MAGIC {
        return Err(SleighError::SlaFormat(
            "invalid or truncated .sla header (expected `sla\\x04`)".to_string(),
        ));
    }
    let decoder = ZlibDecoder::new(&bytes[4..]);
    let mut bounded = decoder.take(MAX_SLA_UNCOMPRESSED + 1);
    let hint = ((bytes.len() as u64)
        .saturating_mul(9)
        .min(MAX_SLA_UNCOMPRESSED)) as usize;
    let mut out = Vec::with_capacity(hint);
    bounded
        .read_to_end(&mut out)
        .map_err(|err| SleighError::SlaFormat(format!("zlib inflation failed: {err}")))?;
    if out.len() as u64 > MAX_SLA_UNCOMPRESSED {
        return Err(SleighError::SlaFormat(format!(
            "inflated .sla payload exceeds limit ({MAX_SLA_UNCOMPRESSED} bytes)"
        )));
    }
    if out.is_empty() {
        return Err(SleighError::SlaFormat(
            "inflated .sla payload is empty".to_string(),
        ));
    }
    Ok(out)
}

#[cold]
#[inline(never)]
fn err_eof() -> SleighError {
    SleighError::SlaFormat("unexpected EOF inside packed .sla stream".to_string())
}

/// Zero-copy streaming cursor over an inflated `PackedDecode` payload.
pub(crate) struct PackedReader<'a> {
    data: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> PackedReader<'a> {
    pub(crate) const fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            depth: 0,
        }
    }

    pub(crate) fn is_eof(&self) -> bool {
        self.pos >= self.data.len()
    }

    pub(crate) const fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    pub(crate) const fn total_len(&self) -> usize {
        self.data.len()
    }

    #[inline]
    fn next_byte(&mut self) -> Result<u8, SleighError> {
        let Some(&b) = self.data.get(self.pos) else {
            return Err(err_eof());
        };
        self.pos += 1;
        Ok(b)
    }

    #[inline]
    fn read_id(&mut self, first: u8) -> Result<u16, SleighError> {
        let mut id = u16::from(first & 0x1f);
        if (first & 0x20) != 0 {
            let ext = self.next_byte()?;
            id = (id << 7) | u16::from(ext & 0x7f);
        }
        Ok(id)
    }

    #[inline]
    fn read_varint_u64(&mut self, count: u8) -> Result<u64, SleighError> {
        const MAX_U64_VARINT_BYTES: usize = 9;
        let n = usize::from(count);
        if n <= MAX_U64_VARINT_BYTES {
            let Some(slice) = self
                .pos
                .checked_add(n)
                .and_then(|end| self.data.get(self.pos..end))
            else {
                return Err(err_eof());
            };
            self.pos += n;
            let mut acc = 0u64;
            for &b in slice {
                acc = (acc << 7) | u64::from(b & 0x7f);
            }
            return Ok(acc);
        }
        let raw = self.read_varint_wide(count)?;
        u64::try_from(raw)
            .map_err(|_err| SleighError::SlaFormat(format!("unsigned int {raw} overflows u64")))
    }

    #[cold]
    fn read_varint_wide(&mut self, count: u8) -> Result<u128, SleighError> {
        const MAX_VARINT_BYTES: usize = 10;
        let n = usize::from(count);
        if n > MAX_VARINT_BYTES {
            return Err(SleighError::SlaFormat(format!(
                "packed integer length {count} exceeds {MAX_VARINT_BYTES} bytes"
            )));
        }
        let Some(slice) = self
            .pos
            .checked_add(n)
            .and_then(|end| self.data.get(self.pos..end))
        else {
            return Err(err_eof());
        };
        self.pos += n;
        let mut acc = 0u128;
        for &b in slice {
            acc = (acc << 7) | u128::from(b & 0x7f);
        }
        Ok(acc)
    }

    /// Peek at the next child element ID if the cursor sits on an element-start marker.
    #[inline]
    pub(crate) fn peek_element(&self) -> Result<Option<u16>, SleighError> {
        let Some(&b) = self.data.get(self.pos) else {
            return Ok(None);
        };
        if (b & 0xc0) != REC_OPEN {
            return Ok(None);
        }
        let mut id = u16::from(b & 0x1f);
        if (b & 0x20) != 0 {
            let Some(&ext) = self.data.get(self.pos + 1) else {
                return Err(SleighError::SlaFormat(
                    "truncated extended element ID".to_string(),
                ));
            };
            id = (id << 7) | u16::from(ext & 0x7f);
        }
        Ok(Some(id))
    }

    /// Consume an element-start marker and return its wire element ID.
    #[inline]
    pub(crate) fn open_element(&mut self) -> Result<u16, SleighError> {
        let b = self.next_byte()?;
        if (b & 0xc0) != REC_OPEN {
            return Err(SleighError::SlaFormat(format!(
                "expected element start at byte {}, got {b:#04x}",
                self.pos - 1
            )));
        }
        if self.depth >= MAX_SLA_DEPTH {
            return Err(SleighError::SlaFormat(format!(
                "element nesting depth exceeds {MAX_SLA_DEPTH}"
            )));
        }
        let id = self.read_id(b)?;
        self.depth += 1;
        Ok(id)
    }

    /// Consume an element-start marker and verify it equals `expected`.
    #[inline]
    pub(crate) fn expect_element(&mut self, expected: u16) -> Result<(), SleighError> {
        let actual = self.open_element()?;
        if actual != expected {
            return Err(SleighError::SlaFormat(format!(
                "expected element id {expected}, got {actual}"
            )));
        }
        Ok(())
    }

    /// Consume an element-end marker and verify it matches `expected`.
    #[inline]
    pub(crate) fn close_element(&mut self, expected: u16) -> Result<(), SleighError> {
        let b = self.next_byte()?;
        if (b & 0xc0) != REC_CLOSE {
            return Err(SleighError::SlaFormat(format!(
                "expected close of element {expected} at byte {}, got {b:#04x}",
                self.pos - 1
            )));
        }
        let actual = self.read_id(b)?;
        if actual != expected {
            return Err(SleighError::SlaFormat(format!(
                "mismatched element close: expected {expected}, got {actual}"
            )));
        }
        self.depth = self.depth.saturating_sub(1);
        Ok(())
    }

    /// Read the next attribute of the currently open element, or `None` when attributes end.
    #[inline]
    pub(crate) fn next_attr(&mut self) -> Result<Option<(u16, PackedValue<'a>)>, SleighError> {
        let Some(&b) = self.data.get(self.pos) else {
            return Ok(None);
        };
        if (b & 0xc0) != REC_ATTR {
            return Ok(None);
        }
        self.pos += 1;
        let id = self.read_id(b)?;
        let type_byte = self.next_byte()?;
        let tc = type_byte >> 4;
        let lc = type_byte & 0x0f;
        let val = match tc {
            1 => PackedValue::Bool(lc != 0),
            2 => {
                let raw = self.read_varint_u64(lc)?;
                let signed = i64::try_from(raw).map_err(|_err| {
                    SleighError::SlaFormat(format!("positive signed int {raw} overflows i64"))
                })?;
                PackedValue::Signed(signed)
            }
            3 => {
                let raw = self.read_varint_u64(lc)?;
                let max_neg = (i64::MAX as u64) + 1;
                if raw > max_neg {
                    return Err(SleighError::SlaFormat(format!(
                        "negative signed int -{raw} underflows i64"
                    )));
                }
                PackedValue::Signed(0i64.wrapping_sub(raw as i64))
            }
            4 => PackedValue::Unsigned(self.read_varint_u64(lc)?),
            5 => {
                let raw = self.read_varint_u64(lc)?;
                let idx = u32::try_from(raw).map_err(|_err| {
                    SleighError::SlaFormat(format!("space index {raw} overflows u32"))
                })?;
                PackedValue::Space(idx)
            }
            6 => PackedValue::SpecialSpace(lc),
            7 => {
                let raw_len = self.read_varint_u64(lc)?;
                let slen = usize::try_from(raw_len).map_err(|_err| {
                    SleighError::SlaFormat(format!("string length {raw_len} overflows usize"))
                })?;
                let end = self
                    .pos
                    .checked_add(slen)
                    .ok_or_else(|| SleighError::SlaFormat("string offset overflow".to_string()))?;
                let slice = self.data.get(self.pos..end).ok_or_else(|| {
                    SleighError::SlaFormat("truncated string attribute in .sla stream".to_string())
                })?;
                self.pos = end;
                let text = std::str::from_utf8(slice).map_err(|err| {
                    SleighError::SlaFormat(format!("invalid UTF-8 attribute string: {err}"))
                })?;
                PackedValue::Str(text)
            }
            other => {
                return Err(SleighError::SlaFormat(format!(
                    "unknown packed attribute typecode {other}"
                )));
            }
        };
        Ok(Some((id, val)))
    }

    /// Skip all remaining attributes and nested children of an open element until its close tag.
    #[inline]
    pub(crate) fn skip_element_body(&mut self, expected: u16) -> Result<(), SleighError> {
        // Fast path for childless elements (`<scope>`, `<print>`, `<opprint>`, `<nametab>`)
        // so we avoid initializing the 514-byte nesting stack on every leaf skip.
        while self.next_attr()?.is_some() {}
        if self.peek_element()?.is_none() {
            return self.close_element(expected);
        }
        self.skip_element_body_nested(expected)
    }

    #[cold]
    fn skip_element_body_nested(&mut self, expected: u16) -> Result<(), SleighError> {
        let mut stack = [0u16; MAX_SLA_DEPTH + 1];
        stack[0] = expected;
        let mut sp = 1usize;
        while sp > 0 {
            let top = stack[sp - 1];
            while self.next_attr()?.is_some() {}
            if self.peek_element()?.is_some() {
                let child = self.open_element()?;
                stack[sp] = child;
                sp += 1;
            } else {
                self.close_element(top)?;
                sp -= 1;
            }
        }
        Ok(())
    }
}

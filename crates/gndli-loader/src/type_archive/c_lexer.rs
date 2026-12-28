// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room C header lexer, `#define` integer harvester, and builtin scalar classifier.

use std::collections::BTreeMap;

use gndli_core::TypeDef;

use crate::error::LoaderError;
use crate::type_archive::DataModel;

/// Maximum C header source size accepted (`16 MiB`).
const MAX_HEADER_BYTES: usize = 16 * 1024 * 1024;
/// Maximum token count accepted from a single header.
const MAX_HEADER_TOKENS: usize = 2_000_000;

pub(crate) fn hdr_err(line: usize, msg: impl Into<String>) -> LoaderError {
    LoaderError::TypeArchive(format!("C header line {line}: {}", msg.into()))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum TokKind {
    Ident(String),
    Int(i128),
    StrLit,
    CharLit(i128),
    Ellipsis,
    Shl,
    Shr,
    LBrace,
    RBrace,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Semi,
    Comma,
    Colon,
    Star,
    Eq,
    Plus,
    Minus,
    Slash,
    Percent,
    Amp,
    Pipe,
    Caret,
    Tilde,
    Bang,
}

#[derive(Clone, Debug)]
pub(crate) struct Token {
    pub(crate) kind: TokKind,
    pub(crate) line: usize,
}

pub(crate) struct LexOutput {
    pub(crate) tokens: Vec<Token>,
    pub(crate) defines: BTreeMap<String, i128>,
}

pub(crate) fn lex_header(source: &str) -> Result<LexOutput, LoaderError> {
    if source.len() > MAX_HEADER_BYTES {
        return Err(LoaderError::TypeArchive(format!(
            "C header size {} exceeds limit {MAX_HEADER_BYTES} bytes",
            source.len()
        )));
    }
    let bytes = source.as_bytes();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut at_line_start = true;
    let mut tokens = Vec::new();
    let mut defines = BTreeMap::new();

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\n' {
            line += 1;
            i += 1;
            at_line_start = true;
            continue;
        }
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Line comment.
        if b == b'/' && bytes.get(i + 1) == Some(&b'/') {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Block comment.
        if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
            let start_line = line;
            i += 2;
            let mut closed = false;
            while i + 1 < bytes.len() {
                if bytes[i] == b'\n' {
                    line += 1;
                }
                if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    i += 2;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                return Err(hdr_err(start_line, "unterminated block comment"));
            }
            continue;
        }
        // Preprocessor directive (harvest simple `#define NAME INT`).
        if b == b'#' && at_line_start {
            let start = i + 1;
            i += 1;
            let mut escaped = false;
            while i < bytes.len() {
                let c = bytes[i];
                if c == b'\n' {
                    line += 1;
                    i += 1;
                    if !escaped {
                        break;
                    }
                    escaped = false;
                } else if c == b'\\' {
                    escaped = true;
                    i += 1;
                } else {
                    if !c.is_ascii_whitespace() && c != b'\r' {
                        escaped = false;
                    }
                    i += 1;
                }
            }
            let dir_text = &source[start..i];
            if let Some(def) = try_parse_int_define(dir_text, &defines) {
                let _prev = defines.insert(def.name, def.value);
            }
            at_line_start = true;
            continue;
        }
        at_line_start = false;

        if tokens.len() >= MAX_HEADER_TOKENS {
            return Err(hdr_err(line, "C header token count exceeds safety limit"));
        }

        // String literal.
        if b == b'"' {
            let start_line = line;
            i += 1;
            let mut closed = false;
            while i < bytes.len() {
                let c = bytes[i];
                i += 1;
                if c == b'\\' && i < bytes.len() {
                    if bytes[i] == b'\n' {
                        line += 1;
                    }
                    i += 1;
                } else if c == b'"' {
                    closed = true;
                    break;
                } else if c == b'\n' {
                    line += 1;
                }
            }
            if !closed {
                return Err(hdr_err(start_line, "unterminated string literal"));
            }
            tokens.push(Token {
                kind: TokKind::StrLit,
                line: start_line,
            });
            continue;
        }
        // Character literal.
        if b == b'\'' {
            let start_line = line;
            i += 1;
            let mut val = 0i128;
            let mut closed = false;
            while i < bytes.len() {
                let c = bytes[i];
                i += 1;
                if c == b'\\' && i < bytes.len() {
                    let esc = bytes[i];
                    i += 1;
                    val = i128::from(match esc {
                        b'n' => b'\n',
                        b'r' => b'\r',
                        b't' => b'\t',
                        b'0' => 0,
                        other => other,
                    });
                } else if c == b'\'' {
                    closed = true;
                    break;
                } else {
                    val = (val << 8) | i128::from(c);
                }
            }
            if !closed {
                return Err(hdr_err(start_line, "unterminated character literal"));
            }
            tokens.push(Token {
                kind: TokKind::CharLit(val),
                line: start_line,
            });
            continue;
        }
        // Identifier.
        if b.is_ascii_alphabetic() || b == b'_' || b == b'$' {
            let start = i;
            i += 1;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'$')
            {
                i += 1;
            }
            tokens.push(Token {
                kind: TokKind::Ident(source[start..i].to_string()),
                line,
            });
            continue;
        }
        // Integer literal.
        if b.is_ascii_digit() {
            let start = i;
            if b == b'0' && matches!(bytes.get(i + 1), Some(b'x' | b'X')) {
                i += 2;
                while i < bytes.len() && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'_') {
                    i += 1;
                }
            } else if b == b'0' && matches!(bytes.get(i + 1), Some(b'b' | b'B')) {
                i += 2;
                while i < bytes.len() && matches!(bytes[i], b'0' | b'1' | b'_') {
                    i += 1;
                }
            } else {
                while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                    i += 1;
                }
            }
            let num_slice = &source[start..i];
            while i < bytes.len() && matches!(bytes[i], b'u' | b'U' | b'l' | b'L') {
                i += 1;
            }
            let val = parse_c_int(num_slice).ok_or_else(|| {
                hdr_err(
                    line,
                    format!("invalid or overflowing integer literal `{num_slice}`"),
                )
            })?;
            tokens.push(Token {
                kind: TokKind::Int(val),
                line,
            });
            continue;
        }
        // Punctuators.
        if bytes.get(i..i + 3) == Some(b"...".as_slice()) {
            tokens.push(Token {
                kind: TokKind::Ellipsis,
                line,
            });
            i += 3;
            continue;
        }
        if bytes.get(i..i + 2) == Some(b"<<".as_slice()) {
            tokens.push(Token {
                kind: TokKind::Shl,
                line,
            });
            i += 2;
            continue;
        }
        if bytes.get(i..i + 2) == Some(b">>".as_slice()) {
            tokens.push(Token {
                kind: TokKind::Shr,
                line,
            });
            i += 2;
            continue;
        }
        let single = match b {
            b'{' => Some(TokKind::LBrace),
            b'}' => Some(TokKind::RBrace),
            b'(' => Some(TokKind::LParen),
            b')' => Some(TokKind::RParen),
            b'[' => Some(TokKind::LBracket),
            b']' => Some(TokKind::RBracket),
            b';' => Some(TokKind::Semi),
            b',' => Some(TokKind::Comma),
            b':' => Some(TokKind::Colon),
            b'*' => Some(TokKind::Star),
            b'=' => Some(TokKind::Eq),
            b'+' => Some(TokKind::Plus),
            b'-' => Some(TokKind::Minus),
            b'/' => Some(TokKind::Slash),
            b'%' => Some(TokKind::Percent),
            b'&' => Some(TokKind::Amp),
            b'|' => Some(TokKind::Pipe),
            b'^' => Some(TokKind::Caret),
            b'~' => Some(TokKind::Tilde),
            b'!' => Some(TokKind::Bang),
            _ => None,
        };
        if let Some(kind) = single {
            tokens.push(Token { kind, line });
        }
        i += 1;
    }

    Ok(LexOutput { tokens, defines })
}

struct ParsedDefine {
    name: String,
    value: i128,
}

fn try_parse_int_define(dir_text: &str, existing: &BTreeMap<String, i128>) -> Option<ParsedDefine> {
    let trimmed = dir_text.trim();
    let rest = trimmed.strip_prefix("define")?;
    if !rest.starts_with(char::is_whitespace) {
        return None;
    }
    let rest = rest.trim_start();
    let mut name_end = 0usize;
    for (idx, ch) in rest.char_indices() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            name_end = idx + ch.len_utf8();
        } else {
            break;
        }
    }
    if name_end == 0 {
        return None;
    }
    let name = &rest[..name_end];
    let after = &rest[name_end..];
    // Function-like macro `#define FOO(x)` has no whitespace before `(`.
    if after.starts_with('(') {
        return None;
    }
    let body = after.split("//").next().unwrap_or(after);
    let body = body.split("/*").next().unwrap_or(body).trim();
    let unwrapped = body.trim_start_matches('(').trim_end_matches(')').trim();
    if let Some(&v) = existing.get(unwrapped) {
        return Some(ParsedDefine {
            name: name.to_string(),
            value: v,
        });
    }
    let cleaned = unwrapped.trim_end_matches(['u', 'U', 'l', 'L']);
    let (neg, digits) = match cleaned.strip_prefix('-') {
        Some(d) => (true, d.trim()),
        None => (false, cleaned.strip_prefix('+').unwrap_or(cleaned).trim()),
    };
    let val = parse_c_int(digits)?;
    Some(ParsedDefine {
        name: name.to_string(),
        value: if neg { val.wrapping_neg() } else { val },
    })
}

fn parse_c_int(raw: &str) -> Option<i128> {
    let s = raw.replace('_', "");
    let res = if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u128::from_str_radix(hex, 16)
    } else if let Some(bin) = s.strip_prefix("0b").or_else(|| s.strip_prefix("0B")) {
        u128::from_str_radix(bin, 2)
    } else if s.len() > 1 && s.starts_with('0') {
        u128::from_str_radix(&s[1..], 8)
    } else {
        s.parse::<u128>()
    };
    match res {
        Ok(u) => Some(u as i128),
        Err(_err) => None,
    }
}

pub(crate) fn resolve_builtin_words(words: &[String], model: DataModel) -> Option<TypeDef> {
    let mut signed = false;
    let mut unsigned = false;
    let mut short_cnt = 0usize;
    let mut long_cnt = 0usize;
    let mut base: Option<&str> = None;

    for w in words {
        match w.as_str() {
            "signed" => signed = true,
            "unsigned" => unsigned = true,
            "short" => short_cnt += 1,
            "long" => long_cnt += 1,
            "int" => {}
            other => {
                if base.is_some() {
                    return None;
                }
                base = Some(other);
            }
        }
    }
    if signed && unsigned {
        return None;
    }
    let is_signed = !unsigned;
    match base {
        Some("void") => Some(TypeDef::Void),
        Some("bool" | "_Bool") => Some(TypeDef::Bool),
        Some("char") => Some(TypeDef::Int {
            bits: 8,
            signed: is_signed,
        }),
        Some("wchar_t") => Some(TypeDef::Int {
            bits: model.wchar_bytes * 8,
            signed,
        }),
        Some("float") => Some(TypeDef::Float { bits: 32 }),
        Some("double") => Some(TypeDef::Float { bits: 64 }),
        Some("__int8") => Some(TypeDef::Int {
            bits: 8,
            signed: is_signed,
        }),
        Some("__int16") => Some(TypeDef::Int {
            bits: 16,
            signed: is_signed,
        }),
        Some("__int32") => Some(TypeDef::Int {
            bits: 32,
            signed: is_signed,
        }),
        Some("__int64") => Some(TypeDef::Int {
            bits: 64,
            signed: is_signed,
        }),
        Some("__int128") => Some(TypeDef::Int {
            bits: 128,
            signed: is_signed,
        }),
        None => {
            if short_cnt > 0 {
                Some(TypeDef::Int {
                    bits: 16,
                    signed: is_signed,
                })
            } else if long_cnt >= 2 {
                Some(TypeDef::Int {
                    bits: 64,
                    signed: is_signed,
                })
            } else if long_cnt == 1 {
                Some(TypeDef::Int {
                    bits: model.long_bytes * 8,
                    signed: is_signed,
                })
            } else {
                Some(TypeDef::Int {
                    bits: 32,
                    signed: is_signed,
                })
            }
        }
        Some(_) => None,
    }
}

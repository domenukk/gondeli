//! Comment-, string-, and block-depth-aware Lua 5.4 pre-scanner and probe-mode `periph` stubs
//! preventing double-execution of pure peripheral scripts (`on_read`/`on_write`) during
//! [`crate::lua_bridge::LoadedLuaScript::from_source`].

use gndli_lua::{LuaEngine, LuaValue};

use super::{DEFAULT_LUA_PERIPHERAL_SIZE, map_lua_error};
use crate::error::AgentError;

pub(super) struct StaticPeriphMeta {
    pub(super) name: Option<String>,
    pub(super) base: Option<u64>,
    pub(super) size: Option<u64>,
    pub(super) irq: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Tok {
    Ident(String),
    Str(String),
    Num(String),
    Eq,
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Semi,
    DotOrColon,
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BlockKind {
    Function,
    Do,
    WhileHeader,
    ForHeader,
    If,
    Repeat,
}

/// Match an opening Lua long bracket `[=*[` starting at `bytes[pos]`, returning
/// `(eq_count, content_start)` when matched.
fn match_long_bracket_open(bytes: &[u8], pos: usize) -> Option<(usize, usize)> {
    if bytes.get(pos).copied() != Some(b'[') {
        return None;
    }
    let mut i = pos + 1;
    while i < bytes.len() && bytes[i] == b'=' {
        i += 1;
    }
    if bytes.get(i).copied() == Some(b'[') {
        Some((i - (pos + 1), i + 1))
    } else {
        None
    }
}

/// Find the closing Lua long bracket `]=*]` matching `eq_count` starting at `from`, returning
/// `(content_end, after_close)`.
fn find_long_bracket_close(bytes: &[u8], from: usize, eq_count: usize) -> Option<(usize, usize)> {
    let mut i = from;
    while i < bytes.len() {
        if bytes[i] == b']' {
            let mut j = i + 1;
            let mut eqs = 0usize;
            while j < bytes.len() && bytes[j] == b'=' && eqs < eq_count {
                j += 1;
                eqs += 1;
            }
            if eqs == eq_count && bytes.get(j).copied() == Some(b']') {
                return Some((i, j + 1));
            }
        }
        i += 1;
    }
    None
}

/// Tokenize Lua 5.4 source skipping `--` line comments and `--[=*[...]=*]` long comments,
/// returning `None` on unterminated strings/comments or unsupported escape sequences so the
/// caller falls back to the full Lua VM error path.
fn tokenize_lua(source: &str) -> Option<Vec<Tok>> {
    let bytes = source.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Comments (`--` or `--[=*[...]=*]`).
        if b == b'-' && bytes.get(i + 1).copied() == Some(b'-') {
            i += 2;
            if let Some((eqs, start)) = match_long_bracket_open(bytes, i) {
                let (_end, after) = find_long_bracket_close(bytes, start, eqs)?;
                i = after;
            } else {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            continue;
        }
        // Long bracket string literal `[=*[...]=*]`.
        if let Some((eqs, start)) = match_long_bracket_open(bytes, i) {
            let (end, after) = find_long_bracket_close(bytes, start, eqs)?;
            let Ok(text) = core::str::from_utf8(&bytes[start..end]) else {
                return None;
            };
            let trimmed = text
                .strip_prefix("\r\n")
                .or_else(|| text.strip_prefix('\n'))
                .unwrap_or(text);
            out.push(Tok::Str(trimmed.to_string()));
            i = after;
            continue;
        }
        // Quoted string literal (`"..."` or `'...'`).
        if b == b'"' || b == b'\'' {
            let quote = b;
            i += 1;
            let start = i;
            let mut has_escape = false;
            let mut closed = false;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    has_escape = true;
                    if i + 1 >= bytes.len() {
                        return None;
                    }
                    i += 2;
                    continue;
                }
                if bytes[i] == b'\n' || bytes[i] == b'\r' {
                    return None;
                }
                if bytes[i] == quote {
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                return None;
            }
            let text = if has_escape {
                String::new()
            } else {
                match core::str::from_utf8(&bytes[start..i]) {
                    Ok(s) => s.to_string(),
                    Err(_err) => return None,
                }
            };
            out.push(if has_escape {
                Tok::Other
            } else {
                Tok::Str(text)
            });
            i += 1;
            continue;
        }
        // Identifiers & keywords.
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = match core::str::from_utf8(&bytes[start..i]) {
                Ok(s) => s.to_string(),
                Err(_err) => return None,
            };
            out.push(Tok::Ident(ident));
            continue;
        }
        // Numeric literals.
        if b.is_ascii_digit() {
            let start = i;
            i += 1;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'.')
            {
                i += 1;
            }
            let num = match core::str::from_utf8(&bytes[start..i]) {
                Ok(s) => s.to_string(),
                Err(_err) => return None,
            };
            out.push(Tok::Num(num));
            continue;
        }
        // Punctuation & multi-char operators.
        match b {
            b'=' => {
                if bytes.get(i + 1).copied() == Some(b'=') {
                    out.push(Tok::Other);
                    i += 2;
                } else {
                    out.push(Tok::Eq);
                    i += 1;
                }
            }
            b'~' | b'<' | b'>' | b'/' if bytes.get(i + 1).copied() == Some(b'=') => {
                out.push(Tok::Other);
                i += 2;
            }
            b':' => {
                if bytes.get(i + 1).copied() == Some(b':') {
                    out.push(Tok::Other);
                    i += 2;
                } else {
                    out.push(Tok::DotOrColon);
                    i += 1;
                }
            }
            b'.' => {
                if bytes.get(i + 1).copied() == Some(b'.') {
                    out.push(Tok::Other);
                    i += 2;
                } else {
                    out.push(Tok::DotOrColon);
                    i += 1;
                }
            }
            b'(' => {
                out.push(Tok::LParen);
                i += 1;
            }
            b')' => {
                out.push(Tok::RParen);
                i += 1;
            }
            b'[' => {
                out.push(Tok::LBracket);
                i += 1;
            }
            b']' => {
                out.push(Tok::RBracket);
                i += 1;
            }
            b'{' => {
                out.push(Tok::LBrace);
                i += 1;
            }
            b'}' => {
                out.push(Tok::RBrace);
                i += 1;
            }
            b';' => {
                out.push(Tok::Semi);
                i += 1;
            }
            _ => {
                out.push(Tok::Other);
                i += 1;
            }
        }
    }
    Some(out)
}

fn is_stmt_boundary_after_literal(next: Option<&Tok>) -> bool {
    matches!(next, None | Some(Tok::Semi | Tok::Ident(_)))
}

/// Inspect `source` using a block-balanced Lua 5.4 token scan and return `Ok(Some(meta))` ONLY
/// when `source`:
/// 1. Has strictly balanced blocks (`function`/`do`/`if`/`for`/`while`/`repeat`..`end`/`until`)
///    and delimiters (`()`/`[]`/`{}`), guaranteeing wrapper closure compilation cannot break out;
/// 2. Defines top-level `on_read` and `on_write`;
/// 3. Does not reference `gndli` or define top-level `on_block`/`on_insn`/`on_edge`/`on_syscall`;
/// 4. Assigns any `periph_{name,base,size,irq}` strictly as simple top-level literals.
pub(super) fn try_parse_pure_peripheral_source(
    source: &str,
) -> Result<Option<StaticPeriphMeta>, AgentError> {
    let Some(tokens) = tokenize_lua(source) else {
        return Ok(None);
    };
    let mut blocks: Vec<BlockKind> = Vec::new();
    let mut delims: Vec<u8> = Vec::new();
    let mut has_on_read = false;
    let mut has_on_write = false;
    let mut meta = StaticPeriphMeta {
        name: None,
        base: None,
        size: None,
        irq: None,
    };

    let mut idx = 0usize;
    while idx < tokens.len() {
        let prev = idx.checked_sub(1).and_then(|p| tokens.get(p));
        let prev_is_member = matches!(prev, Some(Tok::DotOrColon));
        let prev_is_local = matches!(prev, Some(Tok::Ident(s)) if s == "local");
        let at_top = blocks.is_empty() && delims.is_empty();

        match &tokens[idx] {
            Tok::LParen => delims.push(b'('),
            Tok::RParen => {
                if delims.pop() != Some(b'(') {
                    return Ok(None);
                }
            }
            Tok::LBracket => delims.push(b'['),
            Tok::RBracket => {
                if delims.pop() != Some(b'[') {
                    return Ok(None);
                }
            }
            Tok::LBrace => delims.push(b'{'),
            Tok::RBrace => {
                if delims.pop() != Some(b'{') {
                    return Ok(None);
                }
            }
            Tok::Ident(word) if !prev_is_member => {
                if word == "gndli" {
                    return Ok(None);
                }
                match word.as_str() {
                    "function" => {
                        if at_top
                            && !prev_is_local
                            && let Some(Tok::Ident(fname)) = tokens.get(idx + 1)
                            && matches!(tokens.get(idx + 2), Some(Tok::LParen))
                        {
                            match fname.as_str() {
                                "on_read" => has_on_read = true,
                                "on_write" => has_on_write = true,
                                "on_block" | "on_insn" | "on_edge" | "on_syscall" => {
                                    return Ok(None);
                                }
                                _ => {}
                            }
                        }
                        blocks.push(BlockKind::Function);
                    }
                    "if" => blocks.push(BlockKind::If),
                    "for" => blocks.push(BlockKind::ForHeader),
                    "while" => blocks.push(BlockKind::WhileHeader),
                    "repeat" => blocks.push(BlockKind::Repeat),
                    "do" => {
                        if matches!(
                            blocks.last(),
                            Some(BlockKind::ForHeader | BlockKind::WhileHeader)
                        ) {
                            if let Some(last) = blocks.last_mut() {
                                *last = BlockKind::Do;
                            }
                        } else {
                            blocks.push(BlockKind::Do);
                        }
                    }
                    "end" => {
                        if !matches!(
                            blocks.pop(),
                            Some(BlockKind::Function | BlockKind::Do | BlockKind::If)
                        ) {
                            return Ok(None);
                        }
                    }
                    "until" => {
                        if blocks.pop() != Some(BlockKind::Repeat) {
                            return Ok(None);
                        }
                    }
                    "on_read" | "on_write" | "on_block" | "on_insn" | "on_edge" | "on_syscall"
                        if at_top
                            && !prev_is_local
                            && matches!(tokens.get(idx + 1), Some(Tok::Eq)) =>
                    {
                        match word.as_str() {
                            "on_read" => has_on_read = true,
                            "on_write" => has_on_write = true,
                            _ => return Ok(None),
                        }
                    }
                    "periph_name" | "periph_base" | "periph_size" | "periph_irq"
                        if matches!(tokens.get(idx + 1), Some(Tok::Eq)) =>
                    {
                        if !at_top || prev_is_local {
                            return Ok(None);
                        }
                        let rhs = tokens.get(idx + 2);
                        let after_rhs = tokens.get(idx + 3);
                        if !is_stmt_boundary_after_literal(after_rhs) {
                            return Ok(None);
                        }
                        match (word.as_str(), rhs) {
                            ("periph_name", Some(Tok::Str(s))) => {
                                if s.trim().is_empty() {
                                    return Err(AgentError::InvalidArgument(
                                        "periph_name must not be empty".to_string(),
                                    ));
                                }
                                meta.name = Some(s.clone());
                            }
                            ("periph_base", Some(Tok::Num(n))) => {
                                let Some(val) = parse_lua_u64_lit(n) else {
                                    return Ok(None);
                                };
                                meta.base = Some(val);
                            }
                            ("periph_size", Some(Tok::Num(n))) => {
                                let Some(val) = parse_lua_u64_lit(n) else {
                                    return Ok(None);
                                };
                                meta.size = Some(val);
                            }
                            ("periph_irq", Some(Tok::Num(n))) => {
                                let Some(val) = parse_lua_u64_lit(n) else {
                                    return Ok(None);
                                };
                                let irq = u32::try_from(val).map_err(|err| {
                                    AgentError::InvalidArgument(format!(
                                        "periph_irq {val} exceeds u32: {err}"
                                    ))
                                })?;
                                meta.irq = Some(irq);
                            }
                            _ => return Ok(None),
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
        idx += 1;
    }

    if !blocks.is_empty() || !delims.is_empty() {
        return Ok(None);
    }
    if has_on_read && has_on_write {
        Ok(Some(meta))
    } else {
        Ok(None)
    }
}

fn parse_lua_u64_lit(raw: &str) -> Option<u64> {
    let s = raw.trim().replace('_', "");
    let (digits, radix) = match s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        Some(hex) => (hex, 16u64),
        None => (s.as_str(), 10u64),
    };
    if digits.is_empty() {
        return None;
    }
    let mut acc: u64 = 0;
    for b in digits.bytes() {
        let d = match b {
            b'0'..=b'9' => u64::from(b - b'0'),
            b'a'..=b'f' if radix == 16 => u64::from(b - b'a' + 10),
            b'A'..=b'F' if radix == 16 => u64::from(b - b'A' + 10),
            _ => return None,
        };
        acc = acc.checked_mul(radix)?.checked_add(d)?;
    }
    Some(acc)
}

pub(super) fn install_probe_periph_stubs(engine: &LuaEngine) -> Result<(), AgentError> {
    engine
        .register_module_raw_fn("periph", "raise_irq", |_call, _args| Ok(Vec::new()))
        .map_err(map_lua_error)?;
    engine
        .register_module_raw_fn("periph", "clear_irq", |_call, _args| Ok(Vec::new()))
        .map_err(map_lua_error)?;
    engine
        .register_module_raw_fn("periph", "name", |_call, _args| {
            Ok(vec![LuaValue::Bytes(b"lua-periph".to_vec())])
        })
        .map_err(map_lua_error)?;
    engine
        .register_module_raw_fn("periph", "base", |_call, _args| Ok(vec![LuaValue::Int(0)]))
        .map_err(map_lua_error)?;
    engine
        .register_module_raw_fn("periph", "size", |_call, _args| {
            Ok(vec![LuaValue::Int(
                i64::try_from(DEFAULT_LUA_PERIPHERAL_SIZE).unwrap_or(0x1000),
            )])
        })
        .map_err(map_lua_error)?;
    engine
        .register_raw_fn("raise_irq", |_call, _args| Ok(Vec::new()))
        .map_err(map_lua_error)?;
    engine
        .register_raw_fn("clear_irq", |_call, _args| Ok(Vec::new()))
        .map_err(map_lua_error)?;
    Ok(())
}

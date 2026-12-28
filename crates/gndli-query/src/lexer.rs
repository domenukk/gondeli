//! Lexical scanner for `GNDQL` (zero panics on arbitrary UTF-8, NUL bytes, or overflow).

use gndli_core::{Address, AddressSpaceId, DEFAULT_RAM_SPACE};

use crate::error::QueryError;

/// Hard bound on token count for a single `GNDQL` source document.
const MAX_TOKENS: usize = 200_000;

/// Hard bound on source length in bytes (8 MiB).
const MAX_SOURCE_BYTES: usize = 8 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum TokenKind {
    Ident(String),
    Int(i128),
    Uint(u128),
    Str(String),
    Addr(Address),
    LParen,
    RParen,
    Comma,
    Dot,
    Plus,
    Star,
    Turnstile, // :-
    QueryMark, // ?-
    Eq,        // = or ==
    Ne,        // !=
    Lt,        // <
    Le,        // <=
    Gt,        // >
    Ge,        // >=
    Eof,
}

#[derive(Clone, Debug)]
pub(crate) struct Token {
    pub(crate) kind: TokenKind,
    pub(crate) line: usize,
    pub(crate) col: usize,
}

pub(crate) fn err(line: usize, col: usize, msg: impl Into<String>) -> QueryError {
    QueryError::ParseError {
        line,
        col,
        msg: msg.into(),
    }
}

pub(crate) struct Lexer<'a> {
    src: &'a str,
    chars: Vec<(usize, char)>,
    pos: usize,
    pub(crate) line: usize,
    pub(crate) col: usize,
}

impl<'a> Lexer<'a> {
    pub(crate) fn new(src: &'a str) -> Self {
        let chars = if src.len() > MAX_SOURCE_BYTES {
            Vec::new()
        } else {
            src.char_indices().collect()
        };
        Self {
            src,
            chars,
            pos: 0,
            line: 1,
            col: 1,
        }
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).map(|&(_, c)| c)
    }

    fn peek_next(&self) -> Option<char> {
        self.chars.get(self.pos + 1).map(|&(_, c)| c)
    }

    fn bump(&mut self) -> Option<char> {
        let &(_, ch) = self.chars.get(self.pos)?;
        self.pos += 1;
        if ch == '\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(ch)
    }

    fn byte_offset(&self) -> usize {
        self.chars
            .get(self.pos)
            .map_or(self.src.len(), |&(idx, _)| idx)
    }

    fn skip_ws_and_comments(&mut self) -> Result<(), QueryError> {
        loop {
            while let Some(c) = self.peek() {
                if c.is_whitespace() {
                    let _ch = self.bump();
                } else {
                    break;
                }
            }
            if self.peek() == Some('/') && self.peek_next() == Some('/') {
                let _s1 = self.bump();
                let _s2 = self.bump();
                while let Some(c) = self.bump() {
                    if c == '\n' {
                        break;
                    }
                }
                continue;
            }
            if self.peek() == Some('/') && self.peek_next() == Some('*') {
                let start_line = self.line;
                let start_col = self.col;
                let _s1 = self.bump();
                let _s2 = self.bump();
                let mut closed = false;
                while let Some(c) = self.bump() {
                    if c == '*' && self.peek() == Some('/') {
                        let _end = self.bump();
                        closed = true;
                        break;
                    }
                }
                if !closed {
                    return Err(err(start_line, start_col, "unterminated block comment"));
                }
                continue;
            }
            break;
        }
        Ok(())
    }

    fn lex_string(&mut self, line: usize, col: usize) -> Result<String, QueryError> {
        let _quote = self.bump();
        let mut out = String::new();
        while let Some(ch) = self.bump() {
            match ch {
                '"' => return Ok(out),
                '\\' => {
                    let Some(esc) = self.bump() else {
                        return Err(err(line, col, "unterminated escape in string literal"));
                    };
                    match esc {
                        '"' => out.push('"'),
                        '\\' => out.push('\\'),
                        'n' => out.push('\n'),
                        'r' => out.push('\r'),
                        't' => out.push('\t'),
                        '0' => out.push('\0'),
                        'x' => {
                            let h1 = self.bump();
                            let h2 = self.bump();
                            let (Some(a), Some(b)) = (h1, h2) else {
                                return Err(err(line, col, "incomplete \\x escape"));
                            };
                            let hex = format!("{a}{b}");
                            let byte = u8::from_str_radix(&hex, 16)
                                .map_err(|_| err(line, col, "invalid \\x hex escape"))?;
                            out.push(char::from(byte));
                        }
                        other => {
                            return Err(err(
                                self.line,
                                self.col,
                                format!("unknown escape sequence `\\{other}`"),
                            ));
                        }
                    }
                }
                '\0' => return Err(err(line, col, "NUL byte inside string literal")),
                other => out.push(other),
            }
        }
        Err(err(line, col, "unterminated string literal"))
    }

    fn lex_number(
        &mut self,
        negative: bool,
        line: usize,
        col: usize,
    ) -> Result<TokenKind, QueryError> {
        let start = self.byte_offset();
        let radix = if self.peek() == Some('0') && matches!(self.peek_next(), Some('x' | 'X')) {
            let _z = self.bump();
            let _x = self.bump();
            16
        } else {
            10
        };
        let digits_start = self.byte_offset();
        while let Some(c) = self.peek() {
            let ok = if radix == 16 {
                c.is_ascii_hexdigit() || c == '_'
            } else {
                c.is_ascii_digit() || c == '_'
            };
            if ok {
                let _d = self.bump();
            } else {
                break;
            }
        }
        let digits_raw = &self.src[digits_start..self.byte_offset()];
        let digits: String = digits_raw.chars().filter(|&c| c != '_').collect();
        if digits.is_empty() {
            return Err(err(line, col, "expected digits in integer literal"));
        }
        let unsigned_suffix = if matches!(self.peek(), Some('u' | 'U')) {
            let _u = self.bump();
            true
        } else {
            false
        };
        if let Some(c) = self.peek()
            && (c.is_ascii_alphanumeric() || c == '_')
        {
            return Err(err(
                line,
                col,
                format!("invalid trailing character `{c}` in integer literal"),
            ));
        }
        let mag = u128::from_str_radix(&digits, radix).map_err(|_| {
            err(
                line,
                col,
                format!(
                    "integer literal `{}` overflows 128 bits",
                    &self.src[start..self.byte_offset()]
                ),
            )
        })?;
        if negative {
            if unsigned_suffix {
                return Err(err(line, col, "negative literal cannot have `u` suffix"));
            }
            if mag == (i128::MAX as u128) + 1 {
                return Ok(TokenKind::Int(i128::MIN));
            }
            let signed = i128::try_from(mag)
                .map_err(|_| err(line, col, "negative integer literal overflows i128"))?;
            Ok(TokenKind::Int(-signed))
        } else if unsigned_suffix || radix == 16 {
            Ok(TokenKind::Uint(mag))
        } else if let Ok(signed) = i128::try_from(mag) {
            Ok(TokenKind::Int(signed))
        } else {
            Ok(TokenKind::Uint(mag))
        }
    }

    fn lex_u64_offset(&mut self, line: usize, col: usize) -> Result<u64, QueryError> {
        let radix = if self.peek() == Some('0') && matches!(self.peek_next(), Some('x' | 'X')) {
            let _z = self.bump();
            let _x = self.bump();
            16
        } else {
            10
        };
        let start = self.byte_offset();
        while let Some(c) = self.peek() {
            if (radix == 16 && c.is_ascii_hexdigit()) || (radix == 10 && c.is_ascii_digit()) {
                let _d = self.bump();
            } else {
                break;
            }
        }
        let raw = &self.src[start..self.byte_offset()];
        if raw.is_empty() {
            return Err(err(line, col, "expected address offset"));
        }
        u64::from_str_radix(raw, radix).map_err(|_| err(line, col, "address offset overflows u64"))
    }

    pub(crate) fn tokenize(mut self) -> Result<Vec<Token>, QueryError> {
        if self.src.len() > MAX_SOURCE_BYTES {
            return Err(err(
                1,
                1,
                format!("source exceeds maximum length of {MAX_SOURCE_BYTES} bytes"),
            ));
        }
        let mut tokens = Vec::new();
        loop {
            self.skip_ws_and_comments()?;
            let line = self.line;
            let col = self.col;
            let Some(ch) = self.peek() else {
                tokens.push(Token {
                    kind: TokenKind::Eof,
                    line,
                    col,
                });
                return Ok(tokens);
            };
            if tokens.len() >= MAX_TOKENS {
                return Err(err(line, col, format!("exceeded {MAX_TOKENS} tokens")));
            }
            let kind = match ch {
                '(' => {
                    let _c = self.bump();
                    TokenKind::LParen
                }
                ')' => {
                    let _c = self.bump();
                    TokenKind::RParen
                }
                ',' => {
                    let _c = self.bump();
                    TokenKind::Comma
                }
                '.' => {
                    let _c = self.bump();
                    TokenKind::Dot
                }
                '+' => {
                    let _c = self.bump();
                    TokenKind::Plus
                }
                '*' => {
                    let _c = self.bump();
                    TokenKind::Star
                }
                ':' if self.peek_next() == Some('-') => {
                    let _c1 = self.bump();
                    let _c2 = self.bump();
                    TokenKind::Turnstile
                }
                '?' if self.peek_next() == Some('-') => {
                    let _c1 = self.bump();
                    let _c2 = self.bump();
                    TokenKind::QueryMark
                }
                '=' => {
                    let _c = self.bump();
                    if self.peek() == Some('=') {
                        let _c2 = self.bump();
                    }
                    TokenKind::Eq
                }
                '!' if self.peek_next() == Some('=') => {
                    let _c1 = self.bump();
                    let _c2 = self.bump();
                    TokenKind::Ne
                }
                '<' => {
                    let _c = self.bump();
                    if self.peek() == Some('=') {
                        let _c2 = self.bump();
                        TokenKind::Le
                    } else {
                        TokenKind::Lt
                    }
                }
                '>' => {
                    let _c = self.bump();
                    if self.peek() == Some('=') {
                        let _c2 = self.bump();
                        TokenKind::Ge
                    } else {
                        TokenKind::Gt
                    }
                }
                '"' => TokenKind::Str(self.lex_string(line, col)?),
                '@' => {
                    let _at = self.bump();
                    let off = self.lex_u64_offset(line, col)?;
                    TokenKind::Addr(Address::new(DEFAULT_RAM_SPACE, off))
                }
                '-' => {
                    let _m = self.bump();
                    self.lex_number(true, line, col)?
                }
                c if c.is_ascii_digit() => self.lex_number(false, line, col)?,
                c if c.is_ascii_alphabetic() || c == '_' => {
                    let start = self.byte_offset();
                    while let Some(id_ch) = self.peek() {
                        if id_ch.is_ascii_alphanumeric() || id_ch == '_' {
                            let _c = self.bump();
                        } else {
                            break;
                        }
                    }
                    let word = &self.src[start..self.byte_offset()];
                    // Support space-qualified address literals: `s0:0x1000`.
                    if self.peek() == Some(':')
                        && let Some(rest) = word.strip_prefix('s')
                        && !rest.is_empty()
                        && rest.chars().all(|d| d.is_ascii_digit())
                        && let Ok(space_id) = rest.parse::<u16>()
                    {
                        let _colon = self.bump();
                        let off = self.lex_u64_offset(line, col)?;
                        TokenKind::Addr(Address::new(AddressSpaceId(space_id), off))
                    } else {
                        TokenKind::Ident(word.to_string())
                    }
                }
                other => {
                    return Err(err(
                        line,
                        col,
                        format!("unexpected character `{}`", other.escape_default()),
                    ));
                }
            };
            tokens.push(Token { kind, line, col });
        }
    }
}

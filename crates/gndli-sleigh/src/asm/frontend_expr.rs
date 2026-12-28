//! Constant expression evaluator, symbol environment, and operand rewriter for
//! [`super::frontend`].

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::ArchId;

use crate::error::SleighError;

use super::{asm_err, split_operands};

/// Type-erased symbol resolver reference accepted by the two-pass frontend.
pub(crate) type DynSymResolver<'a> = &'a dyn Fn(&str) -> Option<u64>;

/// Maximum recursion depth for parenthesized and unary constant expressions.
pub(super) const MAX_EXPR_DEPTH: usize = 64;

/// Maximum nesting depth for recursive operand rewriting (`[...]`).
pub(super) const MAX_OPERAND_DEPTH: usize = 32;

const RADIX_BIN: u32 = 2;
const RADIX_OCT: u32 = 8;
const RADIX_DEC: u32 = 10;
const RADIX_HEX: u32 = 16;

#[derive(Clone, Debug)]
pub(super) struct LocalEntry {
    pub(super) stmt_idx: usize,
    pub(super) addr: u64,
}

pub(super) struct SymbolEnv<'a> {
    pub(super) arch: ArchId,
    pub(super) pc: u64,
    pub(super) stmt_idx: usize,
    pub(super) pass: usize,
    pub(super) labels: &'a BTreeMap<String, u64>,
    pub(super) defined_labels: &'a BTreeSet<String>,
    pub(super) locals: &'a BTreeMap<u32, Vec<LocalEntry>>,
    pub(super) defined_locals: &'a BTreeMap<u32, Vec<usize>>,
    pub(super) equs: &'a BTreeMap<String, i128>,
    pub(super) defined_equs: &'a BTreeSet<String>,
    pub(super) resolver: Option<DynSymResolver<'a>>,
    pub(super) had_unresolved: bool,
}

impl SymbolEnv<'_> {
    pub(super) fn resolve_ident(
        &mut self,
        name: &str,
        allow_external: bool,
    ) -> Result<Option<i128>, SleighError> {
        if let Some(val) = self.resolve_local_ref(name) {
            return Ok(Some(val));
        }
        if let Some(&addr) = self.labels.get(name) {
            return Ok(Some(i128::from(addr)));
        }
        if let Some(&val) = self.equs.get(name) {
            return Ok(Some(val));
        }
        if self.defined_labels.contains(name) || self.defined_equs.contains(name) {
            self.had_unresolved = true;
            if self.pass == 0 {
                return Ok(Some(i128::from(self.pc)));
            }
            return Err(asm_err(format!("unresolved forward symbol `{name}`")));
        }
        if allow_external
            && let Some(cb) = self.resolver
            && let Some(addr) = cb(name)
        {
            return Ok(Some(i128::from(addr)));
        }
        Ok(None)
    }

    pub(super) fn resolve_local_ref(&mut self, name: &str) -> Option<i128> {
        let (digits, is_fwd) =
            if let Some(d) = name.strip_suffix('f').or_else(|| name.strip_suffix('F')) {
                (d, true)
            } else {
                let d = name.strip_suffix('b').or_else(|| name.strip_suffix('B'))?;
                (d, false)
            };
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let num: u32 = match digits.parse() {
            Ok(v) => v,
            Err(_err) => return None,
        };
        let defs = self.defined_locals.get(&num)?;
        let has_target = if is_fwd {
            defs.iter().any(|&idx| idx > self.stmt_idx)
        } else {
            defs.iter().any(|&idx| idx <= self.stmt_idx)
        };
        if !has_target {
            return None;
        }
        if let Some(entries) = self.locals.get(&num) {
            if is_fwd {
                if let Some(found) = entries.iter().find(|e| e.stmt_idx > self.stmt_idx) {
                    return Some(i128::from(found.addr));
                }
            } else if let Some(found) = entries.iter().rfind(|e| e.stmt_idx <= self.stmt_idx) {
                return Some(i128::from(found.addr));
            }
        }
        self.had_unresolved = true;
        Some(i128::from(self.pc))
    }

    pub(super) fn is_known_symbol(&self, name: &str) -> bool {
        if let Some(d) = name.strip_suffix(['f', 'F', 'b', 'B'])
            && !d.is_empty()
            && d.bytes().all(|b| b.is_ascii_digit())
            && let Ok(num) = d.parse::<u32>()
            && self.defined_locals.contains_key(&num)
        {
            return true;
        }
        self.labels.contains_key(name)
            || self.equs.contains_key(name)
            || self.defined_labels.contains(name)
            || self.defined_equs.contains(name)
    }

    fn is_reserved_reg_or_kw(&self, ident: &str) -> bool {
        let lower = ident.to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "byte" | "word" | "dword" | "qword" | "ptr" | "lsl" | "lsr" | "asr" | "ror"
        ) {
            return true;
        }
        match self.arch {
            ArchId::X86 => {
                super::x86::parse_x86_reg(&lower, false).is_some()
                    || matches!(lower.as_str(), "eip" | "ip")
            }
            ArchId::X86_64 => {
                super::x86::parse_x86_reg(&lower, true).is_some()
                    || matches!(lower.as_str(), "rip" | "eip" | "ip")
            }
            ArchId::Aarch64 => is_aarch64_reg_name(&lower),
            ArchId::Arm | ArchId::Thumb => super::arm::parse_arm_reg(&lower).is_some(),
            ArchId::Riscv32 | ArchId::Riscv64 => is_riscv_reg_name(&lower),
            ArchId::Mips32 | ArchId::Mips64 => is_mips_reg_name(&lower),
            ArchId::Custom(_) => false,
        }
    }
}

fn is_aarch64_reg_name(lower: &str) -> bool {
    if matches!(lower, "sp" | "wsp" | "fp" | "lr" | "xzr" | "wzr") {
        return true;
    }
    let rest = match lower.strip_prefix(['x', 'w']) {
        Some(r) => r,
        None => return false,
    };
    matches!(rest.parse::<u32>(), Ok(n) if n <= 30)
}

fn is_riscv_reg_name(lower: &str) -> bool {
    if let Some(rest) = lower.strip_prefix('x') {
        return matches!(rest.parse::<u32>(), Ok(n) if n <= 31);
    }
    matches!(
        lower,
        "zero"
            | "ra"
            | "sp"
            | "gp"
            | "tp"
            | "t0"
            | "t1"
            | "t2"
            | "s0"
            | "fp"
            | "s1"
            | "a0"
            | "a1"
            | "a2"
            | "a3"
            | "a4"
            | "a5"
            | "a6"
            | "a7"
            | "s2"
            | "s3"
            | "s4"
            | "s5"
            | "s6"
            | "s7"
            | "s8"
            | "s9"
            | "s10"
            | "s11"
            | "t3"
            | "t4"
            | "t5"
            | "t6"
    )
}

fn is_mips_reg_name(lower: &str) -> bool {
    let clean = lower.strip_prefix('$').unwrap_or(lower);
    matches!(
        clean,
        "zero"
            | "at"
            | "v0"
            | "v1"
            | "a0"
            | "a1"
            | "a2"
            | "a3"
            | "t0"
            | "t1"
            | "t2"
            | "t3"
            | "t4"
            | "t5"
            | "t6"
            | "t7"
            | "t8"
            | "t9"
            | "s0"
            | "s1"
            | "s2"
            | "s3"
            | "s4"
            | "s5"
            | "s6"
            | "s7"
            | "k0"
            | "k1"
            | "gp"
            | "sp"
            | "fp"
            | "s8"
            | "ra"
    )
}

pub(super) fn rewrite_instruction(
    body: &str,
    env: &mut SymbolEnv<'_>,
) -> Result<String, SleighError> {
    let Some(ws) = body.find(char::is_whitespace) else {
        return Ok(body.to_string());
    };
    let mnem = &body[..ws];
    let raw_ops = body[ws..].trim();
    if raw_ops.is_empty() {
        return Ok(mnem.to_string());
    }
    let ops = split_operands(raw_ops);
    let mut out_ops = Vec::with_capacity(ops.len());
    for op in ops {
        out_ops.push(rewrite_operand(op, env, 0)?);
    }
    Ok(format!("{mnem} {}", out_ops.join(", ")))
}

fn rewrite_operand(op: &str, env: &mut SymbolEnv<'_>, depth: usize) -> Result<String, SleighError> {
    if depth >= MAX_OPERAND_DEPTH {
        return Err(asm_err("operand nesting depth exceeded"));
    }
    let trimmed = op.trim();
    if trimmed.starts_with('{') {
        return Ok(trimmed.to_string());
    }
    if let Some(open) = trimmed.find('[')
        && let Some(close) = trimmed.rfind(']')
        && close > open
    {
        let before = &trimmed[..open + 1];
        let inner = &trimmed[open + 1..close];
        let after = &trimmed[close..];
        if inner.contains(',') {
            let parts = split_operands(inner);
            let mut rewritten = Vec::with_capacity(parts.len());
            for p in parts {
                rewritten.push(rewrite_operand(p, env, depth + 1)?);
            }
            return Ok(format!("{before}{}{after}", rewritten.join(", ")));
        }
        let subst = substitute_symbols(inner, env)?;
        return Ok(format!("{before}{subst}{after}"));
    }
    if let Some(open) = trimmed.find('(')
        && let Some(close) = trimmed.rfind(')')
        && close + 1 == trimmed.len()
        && open > 0
    {
        let prefix = trimmed[..open].trim();
        let inner = trimmed[open + 1..close].trim();
        if !inner.is_empty()
            && !inner.contains(['+', '-', '*', '/', '(', ')'])
            && !prefix.ends_with(['+', '-', '*', '/', '&', '|', '^', '<', '>', '~', '#'])
            && env.is_reserved_reg_or_kw(inner)
        {
            let new_prefix = rewrite_scalar(prefix, env)?;
            return Ok(format!("{new_prefix}({inner})"));
        }
    }
    rewrite_scalar(trimmed, env)
}

fn rewrite_scalar(raw: &str, env: &mut SymbolEnv<'_>) -> Result<String, SleighError> {
    let (has_hash, body) = match raw.strip_prefix('#') {
        Some(rest) => (true, rest.trim()),
        None => (false, raw.trim()),
    };
    if body.is_empty() {
        return Ok(raw.to_string());
    }
    if let Some(val) = try_eval_expr_with_env(body, env)? {
        let formatted = format_i128(val);
        return Ok(if has_hash {
            format!("#{formatted}")
        } else {
            formatted
        });
    }
    let subst = substitute_symbols(body, env)?;
    Ok(if has_hash { format!("#{subst}") } else { subst })
}

fn substitute_symbols(text: &str, env: &mut SymbolEnv<'_>) -> Result<String, SleighError> {
    let mut out = String::with_capacity(text.len());
    let mut tok_start: Option<usize> = None;
    for (idx, ch) in text.char_indices() {
        let is_ident = ch.is_ascii_alphanumeric() || ch == '_' || ch == '$';
        match (tok_start, is_ident) {
            (None, true) => tok_start = Some(idx),
            (Some(s), false) => {
                emit_maybe_symbol(&text[s..idx], env, &mut out)?;
                out.push(ch);
                tok_start = None;
            }
            (None, false) => out.push(ch),
            (Some(_), true) => {}
        }
    }
    if let Some(s) = tok_start {
        emit_maybe_symbol(&text[s..], env, &mut out)?;
    }
    Ok(out)
}

fn emit_maybe_symbol(
    tok: &str,
    env: &mut SymbolEnv<'_>,
    out: &mut String,
) -> Result<(), SleighError> {
    if tok.bytes().next().is_some_and(|b| b.is_ascii_digit()) {
        if let Some(val) = env.resolve_local_ref(tok) {
            out.push_str(&format_i128(val));
            return Ok(());
        }
        out.push_str(tok);
        return Ok(());
    }
    if env.is_known_symbol(tok)
        && let Some(val) = env.resolve_ident(tok, false)?
    {
        out.push_str(&format_i128(val));
        return Ok(());
    }
    if !env.is_reserved_reg_or_kw(tok)
        && let Some(val) = env.resolve_ident(tok, true)?
    {
        out.push_str(&format_i128(val));
        return Ok(());
    }
    out.push_str(tok);
    Ok(())
}

fn format_i128(val: i128) -> String {
    if val < 0 {
        format!("-{:#x}", val.unsigned_abs())
    } else {
        format!("{val:#x}")
    }
}

pub(super) fn try_eval_expr_with_env(
    raw: &str,
    env: &mut SymbolEnv<'_>,
) -> Result<Option<i128>, SleighError> {
    let saved_unresolved = env.had_unresolved;
    let mut parser = ExprParser {
        src: raw,
        pos: 0,
        env,
        strict: false,
        depth: 0,
    };
    match parser.parse_or()? {
        Some(val) => {
            parser.skip_ws();
            if parser.pos == parser.src.len() {
                Ok(Some(val))
            } else {
                parser.env.had_unresolved = saved_unresolved;
                Ok(None)
            }
        }
        None => {
            parser.env.had_unresolved = saved_unresolved;
            Ok(None)
        }
    }
}

pub(super) fn eval_expr_with_env(raw: &str, env: &mut SymbolEnv<'_>) -> Result<i128, SleighError> {
    let mut parser = ExprParser {
        src: raw,
        pos: 0,
        env,
        strict: true,
        depth: 0,
    };
    let val = parser
        .parse_or()?
        .ok_or_else(|| asm_err(format!("invalid constant expression `{raw}`")))?;
    parser.skip_ws();
    if parser.pos != parser.src.len() {
        return Err(asm_err(format!(
            "unexpected trailing token `{}` in expression `{raw}`",
            &raw[parser.pos..]
        )));
    }
    Ok(val)
}

struct ExprParser<'a, 'b> {
    src: &'a str,
    pos: usize,
    env: &'a mut SymbolEnv<'b>,
    strict: bool,
    depth: usize,
}

impl ExprParser<'_, '_> {
    fn skip_ws(&mut self) {
        let rest = &self.src[self.pos..];
        let trimmed = rest.trim_start();
        self.pos += rest.len() - trimmed.len();
    }

    fn peek(&self) -> Option<u8> {
        self.src.as_bytes().get(self.pos).copied()
    }

    fn consume_str(&mut self, s: &str) -> bool {
        self.skip_ws();
        if self.src[self.pos..].starts_with(s) {
            self.pos += s.len();
            true
        } else {
            false
        }
    }

    fn expect_rhs(
        &mut self,
        next: fn(&mut Self) -> Result<Option<i128>, SleighError>,
        op: &str,
    ) -> Result<Option<i128>, SleighError> {
        match next(self)? {
            Some(v) => Ok(Some(v)),
            None => self.fail(&format!("expected RHS of `{op}`")),
        }
    }

    fn parse_bin(
        &mut self,
        op: &str,
        next: fn(&mut Self) -> Result<Option<i128>, SleighError>,
        combine: fn(i128, i128) -> i128,
    ) -> Result<Option<i128>, SleighError> {
        let Some(mut lhs) = next(self)? else {
            return Ok(None);
        };
        while self.consume_str(op) {
            let Some(rhs) = self.expect_rhs(next, op)? else {
                return Ok(None);
            };
            lhs = combine(lhs, rhs);
        }
        Ok(Some(lhs))
    }

    fn parse_or(&mut self) -> Result<Option<i128>, SleighError> {
        self.parse_bin("|", Self::parse_xor, |a, b| a | b)
    }

    fn parse_xor(&mut self) -> Result<Option<i128>, SleighError> {
        self.parse_bin("^", Self::parse_and, |a, b| a ^ b)
    }

    fn parse_and(&mut self) -> Result<Option<i128>, SleighError> {
        self.parse_bin("&", Self::parse_shift, |a, b| a & b)
    }

    fn parse_shift(&mut self) -> Result<Option<i128>, SleighError> {
        let Some(mut lhs) = self.parse_add()? else {
            return Ok(None);
        };
        loop {
            let is_left = if self.consume_str("<<") {
                true
            } else if self.consume_str(">>") {
                false
            } else {
                break;
            };
            let op = if is_left { "<<" } else { ">>" };
            let Some(rhs) = self.expect_rhs(Self::parse_add, op)? else {
                return Ok(None);
            };
            let sh = u32::try_from(rhs).map_err(|_err| asm_err("negative or huge shift"))?;
            lhs = if is_left {
                if sh >= 128 { 0 } else { lhs.wrapping_shl(sh) }
            } else if sh >= 128 {
                if lhs < 0 { -1 } else { 0 }
            } else {
                lhs.wrapping_shr(sh)
            };
        }
        Ok(Some(lhs))
    }

    fn parse_add(&mut self) -> Result<Option<i128>, SleighError> {
        let Some(mut lhs) = self.parse_mul()? else {
            return Ok(None);
        };
        loop {
            let is_add = if self.consume_str("+") {
                true
            } else if self.consume_str("-") {
                false
            } else {
                break;
            };
            let Some(rhs) = self.expect_rhs(Self::parse_mul, if is_add { "+" } else { "-" })?
            else {
                return Ok(None);
            };
            lhs = if is_add {
                lhs.wrapping_add(rhs)
            } else {
                lhs.wrapping_sub(rhs)
            };
        }
        Ok(Some(lhs))
    }

    fn parse_mul(&mut self) -> Result<Option<i128>, SleighError> {
        let Some(mut lhs) = self.parse_unary()? else {
            return Ok(None);
        };
        loop {
            let op = if self.consume_str("*") {
                "*"
            } else if self.consume_str("/") {
                "/"
            } else if self.consume_str("%") {
                "%"
            } else {
                break;
            };
            let Some(rhs) = self.expect_rhs(Self::parse_unary, op)? else {
                return Ok(None);
            };
            if op == "*" {
                lhs = lhs.wrapping_mul(rhs);
            } else if rhs == 0 {
                return Err(asm_err("division by zero in constant expression"));
            } else if op == "/" {
                lhs = lhs.wrapping_div(rhs);
            } else {
                lhs = lhs.wrapping_rem(rhs);
            }
        }
        Ok(Some(lhs))
    }

    fn parse_unary(&mut self) -> Result<Option<i128>, SleighError> {
        if self.depth >= MAX_EXPR_DEPTH {
            return Err(asm_err("constant expression nesting depth exceeded"));
        }
        if self.consume_str("+") {
            self.depth += 1;
            let res = self.parse_unary();
            self.depth -= 1;
            return res;
        }
        if self.consume_str("-") {
            self.depth += 1;
            let val = self.parse_unary()?;
            self.depth -= 1;
            let Some(v) = val else {
                return self.fail("expected operand after `-`");
            };
            return Ok(Some(v.wrapping_neg()));
        }
        if self.consume_str("~") {
            self.depth += 1;
            let val = self.parse_unary()?;
            self.depth -= 1;
            let Some(v) = val else {
                return self.fail("expected operand after `~`");
            };
            return Ok(Some(!v));
        }
        self.parse_atom()
    }

    fn parse_atom(&mut self) -> Result<Option<i128>, SleighError> {
        self.skip_ws();
        let Some(b) = self.peek() else {
            return Ok(None);
        };
        if b == b'(' {
            if self.depth >= MAX_EXPR_DEPTH {
                return Err(asm_err("constant expression nesting depth exceeded"));
            }
            self.pos += 1;
            self.depth += 1;
            let val = self.parse_or()?;
            self.depth -= 1;
            if val.is_none() {
                return Ok(None);
            }
            if !self.consume_str(")") {
                return self.fail("missing closing `)` in expression");
            }
            return Ok(val);
        }
        if b == b'\'' {
            return self.parse_char_lit();
        }
        if b.is_ascii_digit() {
            return self.parse_number_or_local();
        }
        if b == b'.' {
            let next = self.src.as_bytes().get(self.pos + 1).copied();
            if next.is_none_or(|c| !(c.is_ascii_alphanumeric() || c == b'_')) {
                self.pos += 1;
                return Ok(Some(i128::from(self.env.pc)));
            }
        }
        if b.is_ascii_alphabetic() || b == b'_' || b == b'.' {
            let start = self.pos;
            while let Some(c) = self.peek() {
                if c.is_ascii_alphanumeric() || c == b'_' || c == b'.' || c == b'$' {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            let ident = &self.src[start..self.pos];
            // Outside strict directive expressions, never let an external SymResolver hijack
            // an architectural register or operand keyword (e.g. `bl`, `a0`, `sp`).
            let allow_ext = self.strict || !self.env.is_reserved_reg_or_kw(ident);
            if let Some(val) = self.env.resolve_ident(ident, allow_ext)? {
                return Ok(Some(val));
            }
            return self.fail(&format!("undefined symbol `{ident}`"));
        }
        Ok(None)
    }

    fn parse_char_lit(&mut self) -> Result<Option<i128>, SleighError> {
        let bytes = self.src.as_bytes();
        self.pos += 1;
        let ch = match bytes.get(self.pos).copied() {
            Some(b'\\') => {
                self.pos += 1;
                match bytes.get(self.pos).copied() {
                    Some(b'n') => b'\n',
                    Some(b'r') => b'\r',
                    Some(b't') => b'\t',
                    Some(b'0') => 0,
                    Some(other) => other,
                    None => return self.fail("unterminated char literal"),
                }
            }
            Some(other) => other,
            None => return self.fail("unterminated char literal"),
        };
        self.pos += 1;
        if bytes.get(self.pos) != Some(&b'\'') {
            return self.fail("unterminated char literal");
        }
        self.pos += 1;
        Ok(Some(i128::from(ch)))
    }

    fn parse_number_or_local(&mut self) -> Result<Option<i128>, SleighError> {
        let start = self.pos;
        while let Some(c) = self.peek() {
            if c.is_ascii_alphanumeric() || c == b'_' {
                self.pos += 1;
            } else {
                break;
            }
        }
        let tok = &self.src[start..self.pos];
        if let Some(val) = self.env.resolve_local_ref(tok) {
            return Ok(Some(val));
        }
        let clean = tok.replace('_', "");
        let parsed = if let Some(hex) = clean
            .strip_prefix("0x")
            .or_else(|| clean.strip_prefix("0X"))
        {
            u128::from_str_radix(hex, RADIX_HEX)
        } else if let Some(bin) = clean
            .strip_prefix("0b")
            .or_else(|| clean.strip_prefix("0B"))
        {
            u128::from_str_radix(bin, RADIX_BIN)
        } else if let Some(oct) = clean
            .strip_prefix("0o")
            .or_else(|| clean.strip_prefix("0O"))
        {
            u128::from_str_radix(oct, RADIX_OCT)
        } else {
            u128::from_str_radix(&clean, RADIX_DEC)
        };
        let mag = match parsed {
            Ok(v) => v,
            Err(_err) => return self.fail(&format!("invalid integer literal `{tok}`")),
        };
        let val = i128::try_from(mag)
            .map_err(|_err| asm_err(format!("integer literal `{tok}` exceeds i128")))?;
        Ok(Some(val))
    }

    fn fail(&self, msg: &str) -> Result<Option<i128>, SleighError> {
        if self.strict {
            Err(asm_err(msg))
        } else {
            Ok(None)
        }
    }
}

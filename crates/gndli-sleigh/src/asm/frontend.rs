//! Two-pass assembly frontend: comments, labels (including local `1:`/`1b`/`1f`),
//! directives, constant expressions, external symbol resolution, and fixed-point
//! branch relaxation.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{ArchId, Endianness};
use serde::{Deserialize, Serialize};

use crate::error::SleighError;

use super::frontend_expr::{LocalEntry, SymbolEnv, eval_expr_with_env, rewrite_instruction};
use super::{asm_err, split_operands};

pub(crate) use super::frontend_expr::DynSymResolver;

/// Maximum fixed-point relaxation passes allowed for forward labels and branch sizing.
pub const MAX_RELAX_PASSES: usize = 8;

/// Maximum cumulative byte length emitted by a single assembly invocation (16 MiB OOM guard).
pub const MAX_ASM_OUTPUT_BYTES: usize = 16 * 1024 * 1024;

const RADIX_HEX: u32 = 16;

/// Output returned by the two-pass assembler frontend and [`super::Assembler`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssembledCode {
    /// Emitted machine-code and directive payload bytes.
    pub bytes: Vec<u8>,
    /// Number of assembled instructions and data-emitting statements.
    pub statement_count: usize,
}

/// Optional callback resolving external symbol names during assembly.
pub trait SymResolver: Fn(&str) -> Option<u64> {}

impl<F: Fn(&str) -> Option<u64>> SymResolver for F {}

#[derive(Clone, Debug)]
struct ParsedStmt {
    labels: Vec<LabelDef>,
    body: String,
}

#[derive(Clone, Debug)]
enum LabelDef {
    Named(String),
    Local(u32),
}

/// Mode/context callback notified when `.arm` or `.thumb` directives switch instruction mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ModeSwitch {
    Arm,
    Thumb,
}

/// Run the two-pass assembler frontend over `src` starting at `base_addr`.
pub(crate) fn assemble_source<F, M>(
    initial_arch: ArchId,
    endian: Endianness,
    base_addr: u64,
    src: &str,
    resolver: Option<DynSymResolver<'_>>,
    mut encode_insn: F,
    mut on_mode: M,
) -> Result<AssembledCode, SleighError>
where
    F: FnMut(ArchId, u64, &str) -> Result<Vec<u8>, SleighError>,
    M: FnMut(ModeSwitch) -> Result<(), SleighError>,
{
    let stmts = parse_statements(src)?;
    if stmts.is_empty() {
        return Err(asm_err("empty assembly input"));
    }

    let mut defined_labels = BTreeSet::new();
    let mut defined_locals: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    let mut defined_equs = BTreeSet::new();
    for (idx, stmt) in stmts.iter().enumerate() {
        for lbl in &stmt.labels {
            match lbl {
                LabelDef::Named(name) => {
                    if !defined_labels.insert(name.clone()) {
                        return Err(asm_err(format!("duplicate label `{name}`")));
                    }
                }
                LabelDef::Local(num) => {
                    defined_locals.entry(*num).or_default().push(idx);
                }
            }
        }
        if let Some(rest) =
            strip_directive(&stmt.body, ".equ").or_else(|| strip_directive(&stmt.body, ".set"))
            && let Some((name, _expr)) = rest.split_once(',')
        {
            let clean = name.trim();
            if !clean.is_empty() {
                let _ins = defined_equs.insert(clean.to_string());
            }
        }
    }

    let mut labels: BTreeMap<String, u64> = BTreeMap::new();
    let mut locals: BTreeMap<u32, Vec<LocalEntry>> = BTreeMap::new();
    let mut equs: BTreeMap<String, i128> = BTreeMap::new();
    let mut prev_bytes: Option<Vec<u8>> = None;

    for pass in 0..MAX_RELAX_PASSES {
        let mut cur_arch = initial_arch;
        match initial_arch {
            ArchId::Arm => on_mode(ModeSwitch::Arm)?,
            ArchId::Thumb => on_mode(ModeSwitch::Thumb)?,
            _ => {}
        }
        let mut next_labels: BTreeMap<String, u64> = BTreeMap::new();
        let mut next_locals: BTreeMap<u32, Vec<LocalEntry>> = BTreeMap::new();
        let mut next_equs: BTreeMap<String, i128> = equs.clone();
        let mut out = Vec::new();
        let mut pc = base_addr;
        let mut stmt_count = 0usize;
        let mut any_unresolved = false;

        for (stmt_idx, stmt) in stmts.iter().enumerate() {
            for lbl in &stmt.labels {
                match lbl {
                    LabelDef::Named(name) => {
                        let _prev = next_labels.insert(name.clone(), pc);
                        let _cur = labels.insert(name.clone(), pc);
                    }
                    LabelDef::Local(num) => {
                        next_locals
                            .entry(*num)
                            .or_default()
                            .push(LocalEntry { stmt_idx, addr: pc });
                        let list = locals.entry(*num).or_default();
                        if let Some(existing) = list.iter_mut().find(|e| e.stmt_idx == stmt_idx) {
                            existing.addr = pc;
                        } else {
                            list.push(LocalEntry { stmt_idx, addr: pc });
                        }
                    }
                }
            }
            let body = stmt.body.trim();
            if body.is_empty() {
                continue;
            }
            let mut env = SymbolEnv {
                arch: cur_arch,
                pc,
                stmt_idx,
                pass,
                labels: &labels,
                defined_labels: &defined_labels,
                locals: &locals,
                defined_locals: &defined_locals,
                equs: &next_equs,
                defined_equs: &defined_equs,
                resolver,
                had_unresolved: false,
            };

            if body.starts_with('.') {
                if let Some(equ_rest) =
                    strip_directive(body, ".equ").or_else(|| strip_directive(body, ".set"))
                {
                    let (raw_name, raw_expr) = equ_rest
                        .split_once(',')
                        .ok_or_else(|| asm_err(format!("malformed `.equ` directive `{body}`")))?;
                    let name = raw_name.trim();
                    if name.is_empty() {
                        return Err(asm_err("empty symbol name in `.equ`"));
                    }
                    let val = eval_expr_with_env(raw_expr, &mut env)?;
                    any_unresolved |= env.had_unresolved;
                    let _prev = next_equs.insert(name.to_string(), val);
                    continue;
                }
                let lower = body.to_ascii_lowercase();
                if lower == ".arm" || lower == ".code 32" {
                    if matches!(initial_arch, ArchId::Arm | ArchId::Thumb) {
                        cur_arch = ArchId::Arm;
                    }
                    on_mode(ModeSwitch::Arm)?;
                    continue;
                }
                if lower == ".thumb" || lower == ".code 16" {
                    if matches!(initial_arch, ArchId::Arm | ArchId::Thumb) {
                        cur_arch = ArchId::Thumb;
                    }
                    on_mode(ModeSwitch::Thumb)?;
                    continue;
                }
                let remaining = MAX_ASM_OUTPUT_BYTES.saturating_sub(out.len());
                let dir_bytes = emit_directive(body, endian, remaining, &mut env)?;
                any_unresolved |= env.had_unresolved;
                check_total_len(out.len(), dir_bytes.len())?;
                pc = pc.wrapping_add(dir_bytes.len() as u64);
                out.extend_from_slice(&dir_bytes);
                stmt_count += 1;
                continue;
            }

            let rewritten = rewrite_instruction(body, &mut env)?;
            any_unresolved |= env.had_unresolved;
            let encoded = encode_insn(cur_arch, pc, &rewritten)?;
            check_total_len(out.len(), encoded.len())?;
            pc = pc.wrapping_add(encoded.len() as u64);
            out.extend_from_slice(&encoded);
            stmt_count += 1;
        }

        labels = next_labels;
        locals = next_locals;
        equs = next_equs;

        if !any_unresolved {
            if let Some(ref prev) = prev_bytes
                && prev == &out
            {
                return Ok(AssembledCode {
                    bytes: out,
                    statement_count: stmt_count,
                });
            }
            if defined_labels.is_empty() && defined_locals.is_empty() && defined_equs.is_empty() {
                return Ok(AssembledCode {
                    bytes: out,
                    statement_count: stmt_count,
                });
            }
            prev_bytes = Some(out);
        } else {
            prev_bytes = Some(out);
        }
    }

    Err(asm_err(format!(
        "assembly branch relaxation did not converge within {MAX_RELAX_PASSES} passes"
    )))
}

fn check_total_len(current: usize, add: usize) -> Result<(), SleighError> {
    if current
        .checked_add(add)
        .is_none_or(|n| n > MAX_ASM_OUTPUT_BYTES)
    {
        return Err(asm_err(format!(
            "assembled output exceeds maximum {MAX_ASM_OUTPUT_BYTES} bytes"
        )));
    }
    Ok(())
}

fn strip_comments_and_split(src: &str) -> Result<Vec<String>, SleighError> {
    let mut cleaned = String::with_capacity(src.len());
    let mut iter = src.char_indices().peekable();
    let mut in_str = false;
    let mut in_char = false;

    while let Some((idx, ch)) = iter.next() {
        if in_str {
            cleaned.push(ch);
            if ch == '\\'
                && let Some((_, next_ch)) = iter.next()
            {
                cleaned.push(next_ch);
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        if in_char {
            cleaned.push(ch);
            if ch == '\\'
                && let Some((_, next_ch)) = iter.next()
            {
                cleaned.push(next_ch);
            } else if ch == '\'' {
                in_char = false;
            }
            continue;
        }
        if ch == '"' {
            in_str = true;
            cleaned.push(ch);
            continue;
        }
        if ch == '\'' {
            in_char = true;
            cleaned.push(ch);
            continue;
        }
        if ch == '/' && iter.peek().is_some_and(|&(_, n)| n == '*') {
            let _star = iter.next();
            let mut closed = false;
            while let Some((_, c)) = iter.next() {
                if c == '*' && iter.peek().is_some_and(|&(_, n)| n == '/') {
                    let _slash = iter.next();
                    closed = true;
                    break;
                }
                if c == '\n' {
                    cleaned.push('\n');
                }
            }
            if !closed {
                return Err(asm_err("unterminated `/*` block comment"));
            }
            cleaned.push(' ');
            continue;
        }
        if ch == '/' && iter.peek().is_some_and(|&(_, n)| n == '/') {
            let _slash = iter.next();
            while let Some(&(_, c)) = iter.peek() {
                if c == '\n' {
                    break;
                }
                let _skip = iter.next();
            }
            continue;
        }
        if ch == '#' && is_hash_comment(&cleaned, src, idx) {
            while let Some(&(_, c)) = iter.peek() {
                if c == '\n' {
                    break;
                }
                let _skip = iter.next();
            }
            continue;
        }
        cleaned.push(ch);
    }

    let mut raw_stmts = Vec::new();
    let mut cur = String::new();
    let mut q_str = false;
    let mut q_char = false;
    let mut chars = cleaned.chars().peekable();
    while let Some(ch) = chars.next() {
        if q_str {
            cur.push(ch);
            if ch == '\\'
                && let Some(next_ch) = chars.next()
            {
                cur.push(next_ch);
            } else if ch == '"' {
                q_str = false;
            }
        } else if q_char {
            cur.push(ch);
            if ch == '\\'
                && let Some(next_ch) = chars.next()
            {
                cur.push(next_ch);
            } else if ch == '\'' {
                q_char = false;
            }
        } else if ch == '"' {
            q_str = true;
            cur.push(ch);
        } else if ch == '\'' {
            q_char = true;
            cur.push(ch);
        } else if ch == '\n' || ch == ';' {
            let trimmed = cur.trim();
            if !trimmed.is_empty() {
                raw_stmts.push(trimmed.to_string());
            }
            cur.clear();
        } else {
            cur.push(ch);
        }
    }
    let tail = cur.trim();
    if !tail.is_empty() {
        raw_stmts.push(tail.to_string());
    }
    Ok(raw_stmts)
}

fn is_hash_comment(cleaned: &str, src: &str, hash_pos: usize) -> bool {
    let line_start = cleaned.rfind('\n').map_or(0, |p| p + 1);
    let prefix = cleaned[line_start..].trim_end();
    if prefix.is_empty() || prefix.ends_with(';') || prefix.ends_with(':') {
        return true;
    }
    let stmt_start = prefix.rfind([';', ':']).map_or(0, |p| p + 1);
    let stmt_prefix = prefix[stmt_start..].trim();
    let last_char = stmt_prefix.chars().next_back().unwrap_or(' ');
    let after_hash = src.get(hash_pos + 1..).unwrap_or("");
    let after_trim = after_hash.trim_start_matches([' ', '\t']);
    let looks_like_imm = after_trim
        .as_bytes()
        .first()
        .is_some_and(|&b| b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'(' | b'~' | b'\''));
    // Immediate positions: right after `,`/`[`/`(`/operators, right after a bare mnemonic
    // (`svc #0`, `brk # 1`), or right after a shift/extend keyword (`lsl #16`).
    if matches!(
        last_char,
        ',' | '[' | '(' | '+' | '-' | '*' | '/' | '&' | '|' | '^'
    ) {
        return false;
    }
    if !stmt_prefix.contains(char::is_whitespace) {
        return !looks_like_imm;
    }
    let last_word = stmt_prefix
        .rsplit(|c: char| c.is_ascii_whitespace() || c == ',')
        .next()
        .unwrap_or("");
    let is_shift_kw = matches!(
        last_word.to_ascii_lowercase().as_str(),
        "lsl"
            | "lsr"
            | "asr"
            | "ror"
            | "uxtb"
            | "uxth"
            | "uxtw"
            | "uxtx"
            | "sxtb"
            | "sxth"
            | "sxtw"
            | "sxtx"
    );
    !(is_shift_kw && looks_like_imm)
}

fn parse_statements(src: &str) -> Result<Vec<ParsedStmt>, SleighError> {
    let raw_stmts = strip_comments_and_split(src)?;
    let mut out = Vec::with_capacity(raw_stmts.len());
    for raw in raw_stmts {
        let mut rest = raw.as_str().trim();
        let mut labels = Vec::new();
        while let Some(colon) = find_leading_label_colon(rest) {
            let lbl_text = rest[..colon].trim();
            if lbl_text.bytes().all(|b| b.is_ascii_digit()) {
                let num: u32 = lbl_text
                    .parse()
                    .map_err(|_err| asm_err(format!("local label `{lbl_text}` exceeds u32")))?;
                labels.push(LabelDef::Local(num));
            } else {
                labels.push(LabelDef::Named(lbl_text.to_string()));
            }
            rest = rest[colon + 1..].trim_start();
        }
        if !labels.is_empty() || !rest.is_empty() {
            out.push(ParsedStmt {
                labels,
                body: rest.to_string(),
            });
        }
    }
    Ok(out)
}

fn find_leading_label_colon(s: &str) -> Option<usize> {
    let mut bytes = s.bytes().enumerate();
    let (_, first) = bytes.next()?;
    let is_num = first.is_ascii_digit();
    if !is_num && !(first.is_ascii_alphabetic() || first == b'_' || first == b'.') {
        return None;
    }
    for (idx, b) in bytes {
        if b == b':' {
            return Some(idx);
        }
        let valid = if is_num {
            b.is_ascii_digit()
        } else {
            b.is_ascii_alphanumeric() || b == b'_' || b == b'.' || b == b'$'
        };
        if !valid {
            return None;
        }
    }
    None
}

fn strip_directive<'a>(body: &'a str, dir: &str) -> Option<&'a str> {
    if body.len() < dir.len() {
        return None;
    }
    let head = &body[..dir.len()];
    if !head.eq_ignore_ascii_case(dir) {
        return None;
    }
    let rest = &body[dir.len()..];
    if rest.is_empty() || rest.starts_with(char::is_whitespace) {
        Some(rest.trim())
    } else {
        None
    }
}

fn emit_directive(
    body: &str,
    endian: Endianness,
    remaining_budget: usize,
    env: &mut SymbolEnv<'_>,
) -> Result<Vec<u8>, SleighError> {
    let (raw_dir, raw_args) = match body.find(char::is_whitespace) {
        Some(idx) => (&body[..idx], body[idx..].trim()),
        None => (body, ""),
    };
    let dir = raw_dir.to_ascii_lowercase();
    match dir.as_str() {
        ".byte" | ".db" => emit_int_list(raw_args, 1, endian, env),
        ".hword" | ".short" | ".dw" => emit_int_list(raw_args, 2, endian, env),
        ".word" | ".long" | ".dd" => emit_int_list(raw_args, 4, endian, env),
        ".quad" | ".dq" => emit_int_list(raw_args, 8, endian, env),
        ".ascii" => emit_strings(raw_args, false),
        ".asciz" | ".string" => emit_strings(raw_args, true),
        ".zero" | ".space" => emit_zero(raw_args, remaining_budget, env),
        ".align" | ".balign" => emit_align(raw_args, remaining_budget, env),
        ".org" => emit_org(raw_args, remaining_budget, env),
        _ => Err(asm_err(format!(
            "unsupported assembler directive `{raw_dir}`"
        ))),
    }
}

fn emit_int_list(
    raw_args: &str,
    width: usize,
    endian: Endianness,
    env: &mut SymbolEnv<'_>,
) -> Result<Vec<u8>, SleighError> {
    let args = split_operands(raw_args);
    if args.is_empty() {
        return Err(asm_err("data directive requires at least one expression"));
    }
    let mut out = Vec::with_capacity(args.len() * width);
    for arg in args {
        let val = eval_expr_with_env(arg, env)?;
        match width {
            1 => out.push((val as i64) as u8),
            2 => out.extend_from_slice(&endian.write_u16((val as i64) as u16)),
            4 => out.extend_from_slice(&endian.write_u32((val as i64) as u32)),
            8 => out.extend_from_slice(&endian.write_u64(val as u64)),
            _ => return Err(asm_err("invalid integer directive width")),
        }
    }
    Ok(out)
}

fn emit_strings(raw_args: &str, nul_terminate: bool) -> Result<Vec<u8>, SleighError> {
    let mut out = Vec::new();
    let bytes = raw_args.as_bytes();
    let mut i = 0usize;
    let mut found = false;
    while i < bytes.len() {
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        if bytes[i] != b'"' {
            return Err(asm_err(format!("expected quoted string in `{raw_args}`")));
        }
        i += 1;
        found = true;
        let mut closed = false;
        while i < bytes.len() {
            let b = bytes[i];
            if b == b'"' {
                i += 1;
                closed = true;
                break;
            }
            if b == b'\\' {
                i += 1;
                let esc = *bytes
                    .get(i)
                    .ok_or_else(|| asm_err("trailing escape in string"))?;
                match esc {
                    b'n' => out.push(b'\n'),
                    b'r' => out.push(b'\r'),
                    b't' => out.push(b'\t'),
                    b'0' => out.push(0),
                    b'\\' => out.push(b'\\'),
                    b'"' => out.push(b'"'),
                    b'x' => {
                        let hex = raw_args
                            .get(i + 1..i + 3)
                            .ok_or_else(|| asm_err("truncated `\\x` escape in string"))?;
                        let v = u8::from_str_radix(hex, RADIX_HEX)
                            .map_err(|_err| asm_err(format!("invalid hex escape `\\x{hex}`")))?;
                        out.push(v);
                        i += 2;
                    }
                    other => out.push(other),
                }
            } else {
                out.push(b);
            }
            i += 1;
        }
        if !closed {
            return Err(asm_err(format!(
                "unterminated string literal in `{raw_args}`"
            )));
        }
        if nul_terminate {
            out.push(0);
        }
    }
    if !found {
        return Err(asm_err(
            "string directive requires at least one quoted string",
        ));
    }
    Ok(out)
}

fn parse_fill(args: &[&str], env: &mut SymbolEnv<'_>) -> Result<u8, SleighError> {
    if args.len() == 2 {
        Ok((eval_expr_with_env(args[1], env)? as i64) as u8)
    } else {
        Ok(0)
    }
}

fn emit_zero(
    raw_args: &str,
    remaining_budget: usize,
    env: &mut SymbolEnv<'_>,
) -> Result<Vec<u8>, SleighError> {
    let args = split_operands(raw_args);
    if args.is_empty() || args.len() > 2 {
        return Err(asm_err("`.zero`/`.space` expects `count [, fill]`"));
    }
    let count_raw = eval_expr_with_env(args[0], env)?;
    let count = usize::try_from(count_raw)
        .map_err(|_err| asm_err(format!("invalid `.zero` count `{count_raw}`")))?;
    if count > remaining_budget {
        return Err(asm_err(format!(
            "`.zero` count {count} exceeds remaining output budget {remaining_budget}"
        )));
    }
    Ok(vec![parse_fill(&args, env)?; count])
}

fn emit_align(
    raw_args: &str,
    remaining_budget: usize,
    env: &mut SymbolEnv<'_>,
) -> Result<Vec<u8>, SleighError> {
    let args = split_operands(raw_args);
    if args.is_empty() || args.len() > 2 {
        return Err(asm_err("`.align`/`.balign` expects `boundary [, fill]`"));
    }
    let align_raw = eval_expr_with_env(args[0], env)?;
    let align = u64::try_from(align_raw)
        .map_err(|_err| asm_err(format!("invalid alignment `{align_raw}`")))?;
    if align <= 1 {
        return Ok(Vec::new());
    }
    if !align.is_power_of_two() || align > MAX_ASM_OUTPUT_BYTES as u64 {
        return Err(asm_err(format!(
            "alignment `{align}` must be a power of two <= {MAX_ASM_OUTPUT_BYTES}"
        )));
    }
    let rem = env.pc & (align - 1);
    let pad = if rem == 0 { 0 } else { (align - rem) as usize };
    if pad > remaining_budget {
        return Err(asm_err(format!(
            "`.align` padding {pad} exceeds remaining output budget {remaining_budget}"
        )));
    }
    Ok(vec![parse_fill(&args, env)?; pad])
}

fn emit_org(
    raw_args: &str,
    remaining_budget: usize,
    env: &mut SymbolEnv<'_>,
) -> Result<Vec<u8>, SleighError> {
    let args = split_operands(raw_args);
    if args.is_empty() || args.len() > 2 {
        return Err(asm_err("`.org` expects `target [, fill]`"));
    }
    let target_raw = eval_expr_with_env(args[0], env)?;
    let target = u64::try_from(target_raw)
        .map_err(|_err| asm_err(format!("invalid `.org` target `{target_raw}`")))?;
    // Unambiguous absolute `.org`: target is an address in the same space as `env.pc`
    // (authors wanting a section-relative offset write `.org base + 0x40` or `.org . + 0x10`).
    if target < env.pc {
        return Err(asm_err(format!(
            "`.org` target {target:#x} moves backwards past current pc {:#x}",
            env.pc
        )));
    }
    let pad = usize::try_from(target - env.pc)
        .map_err(|_err| asm_err("`.org` padding exceeds platform usize"))?;
    if pad > remaining_budget {
        return Err(asm_err(format!(
            "`.org` padding {pad} exceeds remaining output budget {remaining_budget}"
        )));
    }
    Ok(vec![parse_fill(&args, env)?; pad])
}

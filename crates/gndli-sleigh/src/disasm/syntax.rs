//! Disassembly syntax formatters (`Intel` cleanup and `x86`/`x86_64` AT&T formatting).

use crate::disasm::detail::{DisasmDetail, DisasmOperand, parse_signed_int, split_operands};

const WIDTH_BYTE: u32 = 1;
const WIDTH_WORD: u32 = 2;
const WIDTH_DWORD: u32 = 4;
const WIDTH_FWORD: u32 = 6;
const WIDTH_QWORD: u32 = 8;
const WIDTH_TBYTE: u32 = 10;
const WIDTH_OWORD: u32 = 16;
const WIDTH_YMMWORD: u32 = 32;
const WIDTH_ZMMWORD: u32 = 64;

/// Normalized mnemonic and operand string produced by a syntax formatter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FormattedInsn {
    pub(crate) mnemonic: String,
    pub(crate) op_str: String,
}

/// Normalize SLEIGH Intel-order display spacing and optional lowercasing.
pub(crate) fn format_intel_clean(mnemonic: &str, operands: &str, lowercase: bool) -> FormattedInsn {
    let mnem = if lowercase {
        mnemonic.trim().to_ascii_lowercase()
    } else {
        mnemonic.trim().to_string()
    };
    let ops = split_operands(operands)
        .into_iter()
        .map(normalize_operand_spaces)
        .collect::<Vec<_>>()
        .join(", ");
    let op_str = if lowercase {
        ops.to_ascii_lowercase()
    } else {
        ops
    };
    FormattedInsn {
        mnemonic: mnem,
        op_str,
    }
}

fn normalize_operand_spaces(op: &str) -> String {
    let mut out = String::with_capacity(op.len());
    let mut prev_space = false;
    for ch in op.trim().chars() {
        if ch.is_ascii_whitespace() {
            if !prev_space && !out.ends_with('[') && !out.ends_with('(') {
                out.push(' ');
                prev_space = true;
            }
        } else {
            if matches!(ch, ']' | ')') && out.ends_with(' ') {
                let _popped = out.pop();
            }
            out.push(ch);
            prev_space = false;
        }
    }
    out
}

/// Format an `x86` or `x86_64` instruction from SLEIGH/Intel syntax into AT&T syntax.
///
/// Reverses operand order (`dst, src` -> `src, dst`), prefixes registers with `%`
/// and immediates with `$`, converts `[base + index*scale + disp]` into
/// `disp(%base,%index,scale)`, and attaches width suffixes (`b`/`w`/`l`/`q`)
/// inferred from explicit pointer qualifiers or operand register widths.
pub(crate) fn format_x86_att(
    mnemonic: &str,
    operands: &str,
    detail: Option<&DisasmDetail>,
) -> FormattedInsn {
    let base_mnem = mnemonic.trim().to_ascii_lowercase();
    let is_branch = is_x86_branch(&base_mnem);
    let raw_ops = split_operands(operands);

    let mut converted: Vec<ConvertedOp> = Vec::with_capacity(raw_ops.len());
    for (idx, raw) in raw_ops.iter().enumerate() {
        let detail_op = detail.and_then(|d| d.operands.get(idx));
        converted.push(convert_att_operand(raw, detail_op, is_branch));
    }

    let final_mnem = format_att_mnemonic(&base_mnem, &converted);
    converted.reverse();
    let op_str = converted
        .into_iter()
        .map(|c| c.text)
        .collect::<Vec<_>>()
        .join(", ");
    FormattedInsn {
        mnemonic: final_mnem,
        op_str,
    }
}

struct ConvertedOp {
    text: String,
    width: Option<u32>,
    is_mem: bool,
    is_reg: bool,
}

fn convert_att_operand(
    raw: &str,
    detail_op: Option<&DisasmOperand>,
    is_branch: bool,
) -> ConvertedOp {
    let trimmed = raw.trim();
    let (size_hint, body) = strip_ptr_prefix(trimmed);

    if body.contains('[') && body.ends_with(']') {
        let mem_text = convert_att_mem(body);
        let text = if is_branch {
            format!("*{mem_text}")
        } else {
            mem_text
        };
        return ConvertedOp {
            text,
            width: size_hint.or(match detail_op {
                Some(DisasmOperand::Mem { size, .. }) => *size,
                _ => None,
            }),
            is_mem: true,
            is_reg: false,
        };
    }

    let lower = body.to_ascii_lowercase();
    let reg_width = x86_reg_width(&lower).or(match detail_op {
        Some(DisasmOperand::Reg { size, .. }) => Some(*size),
        _ => None,
    });
    if reg_width.is_some() || is_x86_special_reg(&lower) {
        let text = if is_branch {
            format!("*%{lower}")
        } else {
            format!("%{lower}")
        };
        return ConvertedOp {
            text,
            width: reg_width,
            is_mem: false,
            is_reg: true,
        };
    }

    if let Some(val) = parse_signed_int(body) {
        let formatted = if val < 0 {
            format!("-{:#x}", val.unsigned_abs())
        } else {
            format!("{:#x}", val as u64)
        };
        let text = if is_branch {
            formatted
        } else {
            format!("${formatted}")
        };
        return ConvertedOp {
            text,
            width: None,
            is_mem: false,
            is_reg: false,
        };
    }

    ConvertedOp {
        text: lower,
        width: size_hint,
        is_mem: false,
        is_reg: false,
    }
}

fn convert_att_mem(body: &str) -> String {
    let (seg_prefix, bracketed) = match body.split_once(':') {
        Some((seg, rest)) if !seg.contains('[') => (
            format!("%{}:", seg.trim().to_ascii_lowercase()),
            rest.trim(),
        ),
        _ => (String::new(), body),
    };
    let inner = bracketed
        .trim_start_matches('[')
        .trim_end_matches(']')
        .trim();
    if inner.is_empty() {
        return format!("{seg_prefix}()");
    }

    let mut base: Option<String> = None;
    let mut index: Option<String> = None;
    let mut scale: Option<u32> = None;
    let mut disp: i128 = 0;

    struct MemTerm {
        sign: i128,
        text: String,
    }
    let mut sign: i128 = 1;
    let mut cur = String::new();
    let mut terms: Vec<MemTerm> = Vec::new();
    for ch in inner.chars() {
        match ch {
            '+' => {
                let t = cur.trim().to_string();
                if !t.is_empty() {
                    terms.push(MemTerm { sign, text: t });
                    cur.clear();
                }
                sign = 1;
            }
            '-' => {
                let t = cur.trim().to_string();
                if !t.is_empty() {
                    terms.push(MemTerm { sign, text: t });
                    cur.clear();
                    sign = -1;
                } else {
                    sign = -sign;
                }
            }
            other => cur.push(other),
        }
    }
    let tail = cur.trim().to_string();
    if !tail.is_empty() {
        terms.push(MemTerm { sign, text: tail });
    }

    for MemTerm {
        sign: term_sign,
        text: term,
    } in terms
    {
        if let Some((lhs, rhs)) = term.split_once('*') {
            if term_sign < 0 {
                return format!("{seg_prefix}({inner})");
            }
            let l = lhs.trim().to_ascii_lowercase();
            let r = rhs.trim().to_ascii_lowercase();
            if let Some(sc) = parse_signed_int(&r)
                && matches!(sc, 1 | 2 | 4 | 8)
                && (x86_reg_width(&l).is_some() || is_x86_special_reg(&l))
            {
                index = Some(l);
                scale = Some(sc as u32);
                continue;
            }
            if let Some(sc) = parse_signed_int(&l)
                && matches!(sc, 1 | 2 | 4 | 8)
                && (x86_reg_width(&r).is_some() || is_x86_special_reg(&r))
            {
                index = Some(r);
                scale = Some(sc as u32);
                continue;
            }
        }
        let lower = term.to_ascii_lowercase();
        if term_sign == 1 && (x86_reg_width(&lower).is_some() || is_x86_special_reg(&lower)) {
            if base.is_none() {
                base = Some(lower);
            } else if index.is_none() {
                index = Some(lower);
                scale = Some(1);
            }
        } else if let Some(v) = parse_signed_int(&term) {
            disp += term_sign * i128::from(v);
        } else {
            return format!("{seg_prefix}({inner})");
        }
    }

    let disp_str = if disp == 0 && (base.is_some() || index.is_some()) {
        String::new()
    } else if disp < 0 {
        format!("-{:#x}", disp.unsigned_abs())
    } else {
        format!("{:#x}", disp as u64)
    };

    match (base, index) {
        (None, None) => format!("{seg_prefix}{disp_str}"),
        (Some(b), None) => format!("{seg_prefix}{disp_str}(%{b})"),
        (None, Some(i)) => {
            let sc = scale.unwrap_or(1);
            if sc == 1 {
                format!("{seg_prefix}{disp_str}(,%{i},1)")
            } else {
                format!("{seg_prefix}{disp_str}(,%{i},{sc})")
            }
        }
        (Some(b), Some(i)) => {
            let sc = scale.unwrap_or(1);
            format!("{seg_prefix}{disp_str}(%{b},%{i},{sc})")
        }
    }
}

fn format_att_mnemonic(base: &str, ops: &[ConvertedOp]) -> String {
    match base {
        "movzx" => {
            if ops.len() == 2 {
                let dst = ops[0].width.and_then(width_suffix).unwrap_or('l');
                let src = ops[1].width.and_then(width_suffix).unwrap_or('b');
                return format!("movz{src}{dst}");
            }
            return base.to_string();
        }
        "movsx" => {
            if ops.len() == 2 {
                let dst = ops[0].width.and_then(width_suffix).unwrap_or('l');
                let src = ops[1].width.and_then(width_suffix).unwrap_or('b');
                return format!("movs{src}{dst}");
            }
            return base.to_string();
        }
        "movsxd" => {
            if ops.len() == 2 {
                let dst = ops[0].width.and_then(width_suffix).unwrap_or('q');
                let src = ops[1].width.and_then(width_suffix).unwrap_or('l');
                return format!("movs{src}{dst}");
            }
            return "movslq".to_string();
        }
        "cdqe" => return "cltq".to_string(),
        "cqo" => return "cqto".to_string(),
        "cdq" => return "cltd".to_string(),
        "cwde" => return "cwtl".to_string(),
        "cbw" => return "cbtw".to_string(),
        _ => {}
    }

    if !takes_width_suffix(base) {
        return base.to_string();
    }
    // For shift/rotate instructions, operand 1 is the shift count (`cl` / imm), never the target width.
    let width = if is_x86_shift(base) {
        ops.first().and_then(|o| o.width)
    } else {
        ops.iter()
            .filter(|o| o.is_mem)
            .find_map(|o| o.width)
            .or_else(|| ops.iter().filter(|o| o.is_reg).find_map(|o| o.width))
    };
    match width.and_then(width_suffix) {
        Some(sfx) => format!("{base}{sfx}"),
        None => base.to_string(),
    }
}

fn is_x86_shift(mnem: &str) -> bool {
    matches!(
        mnem,
        "shl" | "sal" | "shr" | "sar" | "rol" | "ror" | "rcl" | "rcr"
    )
}

fn width_suffix(width: u32) -> Option<char> {
    match width {
        WIDTH_BYTE => Some('b'),
        WIDTH_WORD => Some('w'),
        WIDTH_DWORD => Some('l'),
        WIDTH_QWORD => Some('q'),
        _ => None,
    }
}

fn takes_width_suffix(mnem: &str) -> bool {
    matches!(
        mnem,
        "mov"
            | "add"
            | "adc"
            | "sub"
            | "sbb"
            | "and"
            | "or"
            | "xor"
            | "cmp"
            | "test"
            | "lea"
            | "push"
            | "pop"
            | "inc"
            | "dec"
            | "neg"
            | "not"
            | "mul"
            | "imul"
            | "div"
            | "idiv"
            | "shl"
            | "sal"
            | "shr"
            | "sar"
            | "rol"
            | "ror"
            | "rcl"
            | "rcr"
            | "xchg"
            | "xadd"
            | "cmpxchg"
            | "bswap"
            | "bt"
            | "bts"
            | "btr"
            | "btc"
            | "bsf"
            | "bsr"
            | "popcnt"
            | "lzcnt"
            | "tzcnt"
    )
}

fn is_x86_branch(mnem: &str) -> bool {
    matches!(
        mnem,
        "jmp" | "call" | "loop" | "loope" | "loopz" | "loopne" | "loopnz" | "jrcxz" | "jecxz"
    ) || (mnem.starts_with('j') && mnem.len() >= 2 && mnem.len() <= 5)
}

fn strip_ptr_prefix(raw: &str) -> (Option<u32>, &str) {
    let lower = raw.to_ascii_lowercase();
    let table: &[(&str, u32)] = &[
        ("zmmword ptr ", WIDTH_ZMMWORD),
        ("ymmword ptr ", WIDTH_YMMWORD),
        ("xmmword ptr ", WIDTH_OWORD),
        ("oword ptr ", WIDTH_OWORD),
        ("tbyte ptr ", WIDTH_TBYTE),
        ("fword ptr ", WIDTH_FWORD),
        ("qword ptr ", WIDTH_QWORD),
        ("dword ptr ", WIDTH_DWORD),
        ("word ptr ", WIDTH_WORD),
        ("byte ptr ", WIDTH_BYTE),
        ("zmmword ", WIDTH_ZMMWORD),
        ("ymmword ", WIDTH_YMMWORD),
        ("xmmword ", WIDTH_OWORD),
        ("oword ", WIDTH_OWORD),
        ("tbyte ", WIDTH_TBYTE),
        ("fword ", WIDTH_FWORD),
        ("qword ", WIDTH_QWORD),
        ("dword ", WIDTH_DWORD),
        ("word ", WIDTH_WORD),
        ("byte ", WIDTH_BYTE),
    ];
    for &(prefix, width) in table {
        if lower.starts_with(prefix) {
            return (Some(width), raw[prefix.len()..].trim());
        }
    }
    (None, raw)
}

fn x86_reg_width(name: &str) -> Option<u32> {
    match name {
        "al" | "cl" | "dl" | "bl" | "ah" | "ch" | "dh" | "bh" | "spl" | "bpl" | "sil" | "dil"
        | "r8b" | "r9b" | "r10b" | "r11b" | "r12b" | "r13b" | "r14b" | "r15b" => Some(WIDTH_BYTE),
        "ax" | "cx" | "dx" | "bx" | "sp" | "bp" | "si" | "di" | "r8w" | "r9w" | "r10w" | "r11w"
        | "r12w" | "r13w" | "r14w" | "r15w" => Some(WIDTH_WORD),
        "eax" | "ecx" | "edx" | "ebx" | "esp" | "ebp" | "esi" | "edi" | "r8d" | "r9d" | "r10d"
        | "r11d" | "r12d" | "r13d" | "r14d" | "r15d" => Some(WIDTH_DWORD),
        "rax" | "rcx" | "rdx" | "rbx" | "rsp" | "rbp" | "rsi" | "rdi" | "r8" | "r9" | "r10"
        | "r11" | "r12" | "r13" | "r14" | "r15" => Some(WIDTH_QWORD),
        _ => None,
    }
}

fn is_indexed_reg(name: &str, prefix: &str, max_idx: u32) -> bool {
    let Some(rest) = name.strip_prefix(prefix) else {
        return false;
    };
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    matches!(rest.parse::<u32>(), Ok(n) if n <= max_idx)
}

fn is_x86_special_reg(name: &str) -> bool {
    matches!(
        name,
        "rip" | "eip" | "ip" | "cs" | "ds" | "es" | "fs" | "gs" | "ss" | "rflags" | "eflags" | "st"
    ) || is_indexed_reg(name, "xmm", 31)
        || is_indexed_reg(name, "ymm", 31)
        || is_indexed_reg(name, "zmm", 31)
        || is_indexed_reg(name, "mm", 7)
        || is_indexed_reg(name, "st", 7)
        || is_indexed_reg(name, "cr", 15)
        || is_indexed_reg(name, "dr", 15)
        || is_indexed_reg(name, "k", 7)
        || (name.starts_with("st(")
            && name.ends_with(')')
            && matches!(name[3..name.len() - 1].parse::<u32>(), Ok(n) if n <= 7))
}

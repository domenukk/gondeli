//! Tier-1 encoder for IA-32 (`x86`) and AMD64 (`x86_64`) instructions.
//!
//! Supports 8/16/32/64-bit GPRs, ModRM/SIB memory operands (`[base + index*scale + disp]`,
//! `[rip + disp]`, absolute `[disp]`), ALU, shifts/rotates, multiply/divide, `movzx`/`movsx`/
//! `movsxd`, `lea`, `push`/`pop`, `cmovcc`, `setcc`, `xchg`, `rep movsb/stosb`, and
//! `rel8`/`rel32` branch relaxation.

use crate::error::SleighError;

use super::{
    asm_err, parse_imm_i128, parse_imm_u64_bits, parse_target_u64, require_arity, x86_rel8,
    x86_rel32,
};

const PFX_16: u8 = 0x66;
const PFX_ADDR32: u8 = 0x67;
const PFX_REP: u8 = 0xf3;
const REX_BASE: u8 = 0x40;
const REX_W: u8 = 0x48;
const REX_R: u8 = 0x04;
const REX_X: u8 = 0x02;
const REX_B: u8 = 0x01;
const MOD_DISP0: u8 = 0x00;
const MOD_DISP8: u8 = 0x40;
const MOD_DISP32: u8 = 0x80;
const MOD_REG: u8 = 0xc0;
const RM_SIB: u8 = 4;
const RM_DISP32: u8 = 5;
const SIB_ABS: u8 = 0x25;
const REG_MASK: u8 = 7;
const REG_EXT: u8 = 8;
const REG_AX: u8 = 0;
const REG_CL: u8 = 1;
const REG_SP: u8 = 4;
const ESC_0F: u8 = 0x0f;
const JMP8_LEN: u64 = 2;
const JMP32_LEN: u64 = 5;
const JCC8_LEN: u64 = 2;
const JCC32_LEN: u64 = 6;
const W8: u8 = 1;
const W16: u8 = 2;
const W32: u8 = 4;
const W64: u8 = 8;
const U8_MAX: i128 = 0xff;
const U16_MAX: i128 = 0xffff;
const U32_MAX: i128 = 0xffff_ffff;
const INT3_VEC: i128 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct X86Reg {
    pub(super) code: u8,
    pub(super) width: u8,
    pub(super) needs_rex: bool,
    pub(super) legacy_hi: bool,
}

const fn reg(code: u8, width: u8) -> X86Reg {
    X86Reg {
        code,
        width,
        needs_rex: false,
        legacy_hi: false,
    }
}

const fn reg_hi(code: u8) -> X86Reg {
    X86Reg {
        code,
        width: W8,
        needs_rex: false,
        legacy_hi: true,
    }
}

const fn reg_rex8(code: u8) -> X86Reg {
    X86Reg {
        code,
        width: W8,
        needs_rex: true,
        legacy_hi: false,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct X86Mem {
    size: Option<u8>,
    addr_is_32: bool,
    rip_rel: bool,
    base: Option<u8>,
    index: Option<u8>,
    scale: u8,
    disp: i32,
}

#[derive(Clone, Copy, Debug)]
enum X86Rm {
    Reg(X86Reg),
    Mem(X86Mem),
}

#[derive(Clone, Copy)]
struct RmFlags {
    prefix_66: bool,
    rex_w: bool,
    force_rex: bool,
    forbid_rex: bool,
}

const fn flags_for(width: u8) -> RmFlags {
    RmFlags {
        prefix_66: width == W16,
        rex_w: width == W64,
        force_rex: false,
        forbid_rex: false,
    }
}

const fn flags_with_reg(width: u8, r: X86Reg) -> RmFlags {
    RmFlags {
        prefix_66: width == W16,
        rex_w: width == W64,
        force_rex: r.needs_rex,
        forbid_rex: r.legacy_hi,
    }
}

const REG_TABLE: &[(&str, X86Reg)] = &[
    ("al", reg(0, W8)),
    ("cl", reg(1, W8)),
    ("dl", reg(2, W8)),
    ("bl", reg(3, W8)),
    ("ah", reg_hi(4)),
    ("ch", reg_hi(5)),
    ("dh", reg_hi(6)),
    ("bh", reg_hi(7)),
    ("spl", reg_rex8(4)),
    ("bpl", reg_rex8(5)),
    ("sil", reg_rex8(6)),
    ("dil", reg_rex8(7)),
    ("ax", reg(0, W16)),
    ("cx", reg(1, W16)),
    ("dx", reg(2, W16)),
    ("bx", reg(3, W16)),
    ("sp", reg(4, W16)),
    ("bp", reg(5, W16)),
    ("si", reg(6, W16)),
    ("di", reg(7, W16)),
    ("eax", reg(0, W32)),
    ("ecx", reg(1, W32)),
    ("edx", reg(2, W32)),
    ("ebx", reg(3, W32)),
    ("esp", reg(4, W32)),
    ("ebp", reg(5, W32)),
    ("esi", reg(6, W32)),
    ("edi", reg(7, W32)),
    ("rax", reg(0, W64)),
    ("rcx", reg(1, W64)),
    ("rdx", reg(2, W64)),
    ("rbx", reg(3, W64)),
    ("rsp", reg(4, W64)),
    ("rbp", reg(5, W64)),
    ("rsi", reg(6, W64)),
    ("rdi", reg(7, W64)),
];

pub(super) fn parse_x86_reg(name: &str, is_64: bool) -> Option<X86Reg> {
    let lower = name.trim().to_ascii_lowercase();
    let found = REG_TABLE
        .iter()
        .find_map(|&(k, v)| (k == lower).then_some(v))
        .or_else(|| parse_ext_reg(&lower))?;
    if !is_64 && (found.width == W64 || found.code >= REG_EXT || found.needs_rex) {
        return None;
    }
    Some(found)
}

fn parse_ext_reg(lower: &str) -> Option<X86Reg> {
    let rest = lower.strip_prefix('r')?;
    let (digits, width) = if let Some(d) = rest.strip_suffix('b') {
        (d, W8)
    } else if let Some(d) = rest.strip_suffix('w') {
        (d, W16)
    } else if let Some(d) = rest.strip_suffix('d') {
        (d, W32)
    } else {
        (rest, W64)
    };
    let num: u8 = match digits.parse() {
        Ok(v) => v,
        Err(_err) => return None,
    };
    (REG_EXT..=15).contains(&num).then(|| reg(num, width))
}

fn parse_mem_size(lower: &str) -> (Option<u8>, &str) {
    let prefixes: &[(&str, u8)] = &[
        ("qword ptr ", W64),
        ("dword ptr ", W32),
        ("word ptr ", W16),
        ("byte ptr ", W8),
        ("qword ", W64),
        ("dword ", W32),
        ("word ", W16),
        ("byte ", W8),
    ];
    for &(pfx, sz) in prefixes {
        if let Some(rest) = lower.strip_prefix(pfx) {
            return (Some(sz), rest.trim());
        }
    }
    (None, lower)
}

fn parse_x86_mem(raw: &str, is_64: bool) -> Result<Option<X86Mem>, SleighError> {
    if !raw.contains('[') {
        return Ok(None);
    }
    let lower = raw.trim().to_ascii_lowercase();
    let (size, rest) = parse_mem_size(&lower);
    let inner = rest
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| asm_err(format!("malformed x86 memory operand `{raw}`")))?;

    struct Term {
        sign: i128,
        text: String,
    }
    let mut terms = Vec::new();
    let mut sign = 1i128;
    let mut cur = String::new();
    for ch in inner.chars() {
        match ch {
            '+' | '-' => {
                let t = cur.trim().to_string();
                if !t.is_empty() {
                    terms.push(Term { sign, text: t });
                    cur.clear();
                    sign = if ch == '+' { 1 } else { -1 };
                } else if ch == '-' {
                    sign = -sign;
                }
            }
            c => cur.push(c),
        }
    }
    if !cur.trim().is_empty() {
        terms.push(Term {
            sign,
            text: cur.trim().to_string(),
        });
    }

    let (mut rip_rel, mut base, mut index, mut scale, mut disp) =
        (false, None::<X86Reg>, None::<X86Reg>, 1u8, 0i128);
    for term in terms {
        if term.text == "rip" {
            if !is_64 || term.sign < 0 || rip_rel {
                return Err(asm_err(format!("invalid rip-relative operand `{raw}`")));
            }
            rip_rel = true;
        } else if let Some((lhs, rhs)) = term.text.split_once('*') {
            if parse_x86_reg(lhs, is_64).is_none() && parse_x86_reg(rhs, is_64).is_none() {
                let a = parse_imm_i128(lhs)?;
                let b = parse_imm_i128(rhs)?;
                let prod = a
                    .checked_mul(b)
                    .and_then(|p| p.checked_mul(term.sign))
                    .ok_or_else(|| asm_err(format!("displacement overflow in `{raw}`")))?;
                disp = disp
                    .checked_add(prod)
                    .ok_or_else(|| asm_err(format!("displacement overflow in `{raw}`")))?;
                continue;
            }
            if term.sign < 0 || index.is_some() {
                return Err(asm_err(format!("invalid SIB index in `{raw}`")));
            }
            let (rt, st) = if parse_x86_reg(lhs, is_64).is_some() {
                (lhs, rhs)
            } else {
                (rhs, lhs)
            };
            let r = parse_x86_reg(rt, is_64)
                .ok_or_else(|| asm_err(format!("invalid index reg in `{raw}`")))?;
            let sc = parse_imm_i128(st)?;
            if !matches!(sc, 1 | 2 | 4 | 8) {
                return Err(asm_err(format!("invalid SIB scale `{sc}` in `{raw}`")));
            }
            index = Some(r);
            scale = sc as u8;
        } else if let Some(r) = parse_x86_reg(&term.text, is_64) {
            if term.sign < 0 {
                return Err(asm_err(format!("negative register in `{raw}`")));
            }
            if base.is_none() {
                base = Some(r);
            } else if index.is_none() {
                if r.code == REG_SP && base.is_some_and(|b| b.code != REG_SP) {
                    // Swap `[rbp + rsp]` -> base=rsp, index=rbp (scale 1).
                    index = base;
                    base = Some(r);
                } else {
                    index = Some(r);
                }
            } else {
                return Err(asm_err(format!("too many registers in `{raw}`")));
            }
        } else {
            let val = parse_imm_i128(&term.text)?;
            let delta = term
                .sign
                .checked_mul(val)
                .ok_or_else(|| asm_err(format!("displacement overflow in `{raw}`")))?;
            disp = disp
                .checked_add(delta)
                .ok_or_else(|| asm_err(format!("displacement overflow in `{raw}`")))?;
        }
    }
    if rip_rel && (base.is_some() || index.is_some()) {
        return Err(asm_err(format!(
            "cannot mix rip with base/index in `{raw}`"
        )));
    }
    let disp32 = if !is_64 && (0..=U32_MAX).contains(&disp) {
        (disp as u32) as i32
    } else {
        i32::try_from(disp).map_err(|_err| asm_err(format!("disp out of i32 in `{raw}`")))?
    };
    let addr_w = match (base, index) {
        (Some(b), Some(i)) if b.width == i.width && matches!(b.width, W32 | W64) => b.width,
        (Some(r), None) | (None, Some(r)) if matches!(r.width, W32 | W64) => r.width,
        (None, None) => {
            if is_64 {
                W64
            } else {
                W32
            }
        }
        _ => return Err(asm_err(format!("invalid address reg widths in `{raw}`"))),
    };
    if index.is_some_and(|r| r.code == REG_SP) {
        return Err(asm_err(format!("esp/rsp cannot be SIB index in `{raw}`")));
    }
    Ok(Some(X86Mem {
        size,
        addr_is_32: addr_w == W32,
        rip_rel,
        base: base.map(|r| r.code),
        index: index.map(|r| r.code),
        scale,
        disp: disp32,
    }))
}

fn parse_rm(raw: &str, is_64: bool) -> Result<Option<X86Rm>, SleighError> {
    if let Some(r) = parse_x86_reg(raw, is_64) {
        return Ok(Some(X86Rm::Reg(r)));
    }
    Ok(parse_x86_mem(raw, is_64)?.map(X86Rm::Mem))
}

fn emit_modrm(
    is_64: bool,
    opcodes: &[u8],
    flags: RmFlags,
    reg_field: u8,
    rm: X86Rm,
    imm: &[u8],
) -> Result<Vec<u8>, SleighError> {
    let mut out = Vec::with_capacity(15);
    let mut rex = if flags.rex_w { REX_W } else { REX_BASE };
    if (reg_field & REG_EXT) != 0 {
        rex |= REX_R;
    }
    let (mut force_rex, mut forbid_rex) = (flags.force_rex, flags.forbid_rex);
    let addr32 = match rm {
        X86Rm::Mem(m) => {
            if m.base.is_some_and(|b| b >= REG_EXT) {
                rex |= REX_B;
            }
            if m.index.is_some_and(|i| i >= REG_EXT) {
                rex |= REX_X;
            }
            is_64 && m.addr_is_32
        }
        X86Rm::Reg(r) => {
            if r.code >= REG_EXT {
                rex |= REX_B;
            }
            force_rex |= r.needs_rex;
            forbid_rex |= r.legacy_hi;
            false
        }
    };
    let emit_rex = force_rex || rex != REX_BASE;
    if emit_rex && !is_64 {
        return Err(asm_err("encoding requires REX prefix (unavailable in x86)"));
    }
    if emit_rex && forbid_rex {
        return Err(asm_err("cannot combine ah/ch/dh/bh with REX operand"));
    }
    if addr32 {
        out.push(PFX_ADDR32);
    }
    if flags.prefix_66 {
        out.push(PFX_16);
    }
    if emit_rex {
        out.push(rex);
    }
    out.extend_from_slice(opcodes);
    let rb = (reg_field & REG_MASK) << 3;
    match rm {
        X86Rm::Reg(r) => out.push(MOD_REG | rb | (r.code & REG_MASK)),
        X86Rm::Mem(m) => emit_mem(&mut out, is_64, rb, m),
    }
    out.extend_from_slice(imm);
    Ok(out)
}

fn emit_mem(out: &mut Vec<u8>, is_64: bool, rb: u8, m: X86Mem) {
    if m.rip_rel {
        out.push(MOD_DISP0 | rb | RM_DISP32);
        out.extend_from_slice(&m.disp.to_le_bytes());
        return;
    }
    let ss = match m.scale {
        2 => 1u8,
        4 => 2,
        8 => 3,
        _ => 0,
    } << 6;
    match (m.base, m.index) {
        (None, None) => {
            if is_64 {
                out.extend_from_slice(&[MOD_DISP0 | rb | RM_SIB, SIB_ABS]);
            } else {
                out.push(MOD_DISP0 | rb | RM_DISP32);
            }
            out.extend_from_slice(&m.disp.to_le_bytes());
        }
        (None, Some(idx)) => {
            out.extend_from_slice(&[
                MOD_DISP0 | rb | RM_SIB,
                ss | ((idx & REG_MASK) << 3) | RM_DISP32,
            ]);
            out.extend_from_slice(&m.disp.to_le_bytes());
        }
        (Some(base), idx_opt) => {
            let blo = base & REG_MASK;
            let (mb, dlen) = if m.disp == 0 && blo != RM_DISP32 {
                (MOD_DISP0, 0)
            } else if i8::try_from(m.disp).is_ok() {
                (MOD_DISP8, 1)
            } else {
                (MOD_DISP32, 4)
            };
            if let Some(idx) = idx_opt {
                out.extend_from_slice(&[mb | rb | RM_SIB, ss | ((idx & REG_MASK) << 3) | blo]);
            } else if blo == RM_SIB {
                out.extend_from_slice(&[mb | rb | RM_SIB, (RM_SIB << 3) | RM_SIB]);
            } else {
                out.push(mb | rb | blo);
            }
            if dlen == 1 {
                out.push((m.disp as i8) as u8);
            } else if dlen == 4 {
                out.extend_from_slice(&m.disp.to_le_bytes());
            }
        }
    }
}

fn cc_code(cond: &str) -> Option<u8> {
    Some(match cond {
        "o" => 0x0,
        "no" => 0x1,
        "b" | "c" | "nae" => 0x2,
        "ae" | "nc" | "nb" => 0x3,
        "e" | "z" => 0x4,
        "ne" | "nz" => 0x5,
        "be" | "na" => 0x6,
        "a" | "nbe" => 0x7,
        "s" => 0x8,
        "ns" => 0x9,
        "p" | "pe" => 0xa,
        "np" | "po" => 0xb,
        "l" | "nge" => 0xc,
        "ge" | "nl" => 0xd,
        "le" | "ng" => 0xe,
        "g" | "nle" => 0xf,
        _ => return None,
    })
}

fn arch_name(is_64: bool) -> &'static str {
    if is_64 { "x86_64" } else { "x86" }
}

fn check_imm(val: i128, bytes: usize, label: &str) -> Result<Vec<u8>, SleighError> {
    let ok = match bytes {
        1 => (i128::from(i8::MIN)..=U8_MAX)
            .contains(&val)
            .then(|| vec![(val as i64) as u8]),
        2 => (i128::from(i16::MIN)..=U16_MAX)
            .contains(&val)
            .then(|| ((val as i64) as u16).to_le_bytes().to_vec()),
        4 => (i128::from(i32::MIN)..=U32_MAX)
            .contains(&val)
            .then(|| ((val as i64) as u32).to_le_bytes().to_vec()),
        _ => None,
    };
    ok.ok_or_else(|| asm_err(format!("{label} immediate `{val:#x}` out of range")))
}

fn rm_width(rm: X86Rm, mnem: &str) -> Result<u8, SleighError> {
    match rm {
        X86Rm::Reg(r) => Ok(r.width),
        X86Rm::Mem(m) => m
            .size
            .ok_or_else(|| asm_err(format!("`{mnem}` memory operand requires size qualifier"))),
    }
}

fn req_rm_pair(
    mnem: &str,
    dst: X86Rm,
    src: X86Rm,
    is_64: bool,
    mr: (u8, u8),
    rm_op: (u8, u8),
) -> Result<Vec<u8>, SleighError> {
    match (dst, src) {
        (X86Rm::Reg(d), X86Rm::Reg(s)) => {
            if d.width != s.width {
                return Err(asm_err(format!("`{mnem}` width mismatch")));
            }
            let op = if d.width == W8 { mr.0 } else { mr.1 };
            emit_modrm(is_64, &[op], flags_with_reg(d.width, s), s.code, dst, &[])
        }
        (X86Rm::Mem(m), X86Rm::Reg(s)) => {
            if m.size.is_some_and(|sz| sz != s.width) {
                return Err(asm_err(format!("`{mnem}` width mismatch")));
            }
            let op = if s.width == W8 { mr.0 } else { mr.1 };
            emit_modrm(is_64, &[op], flags_with_reg(s.width, s), s.code, dst, &[])
        }
        (X86Rm::Reg(d), X86Rm::Mem(m)) => {
            if m.size.is_some_and(|sz| sz != d.width) {
                return Err(asm_err(format!("`{mnem}` width mismatch")));
            }
            let op = if d.width == W8 { rm_op.0 } else { rm_op.1 };
            emit_modrm(is_64, &[op], flags_with_reg(d.width, d), d.code, src, &[])
        }
        (X86Rm::Mem(_), X86Rm::Mem(_)) => {
            Err(asm_err(format!("`{mnem}` cannot take two memory operands")))
        }
    }
}

/// Encode a single IA-32 (`is_64 == false`) or AMD64 (`is_64 == true`) instruction.
pub(super) fn encode_x86(
    addr: u64,
    mnem: &str,
    ops: &[&str],
    is_64: bool,
) -> Result<Vec<u8>, SleighError> {
    if let Some(c) = mnem.strip_prefix('j')
        && let Some(cc) = cc_code(c)
    {
        return encode_jcc(addr, mnem, cc, ops, is_64);
    }
    if let Some(c) = mnem.strip_prefix("cmov")
        && let Some(cc) = cc_code(c)
    {
        return encode_cmov(mnem, cc, ops, is_64);
    }
    if let Some(c) = mnem.strip_prefix("set")
        && let Some(cc) = cc_code(c)
    {
        return encode_setcc(mnem, cc, ops, is_64);
    }
    match mnem {
        "nop" => nullary(mnem, ops, &[0x90]),
        "leave" => nullary(mnem, ops, &[0xc9]),
        "hlt" => nullary(mnem, ops, &[0xf4]),
        "ud2" => nullary(mnem, ops, &[ESC_0F, 0x0b]),
        "trap" | "int3" => nullary(mnem, ops, &[0xcc]),
        "cdq" => nullary(mnem, ops, &[0x99]),
        "cwde" => nullary(mnem, ops, &[0x98]),
        "cqo" if is_64 => nullary(mnem, ops, &[REX_W, 0x99]),
        "cdqe" if is_64 => nullary(mnem, ops, &[REX_W, 0x98]),
        "syscall" if is_64 => nullary(mnem, ops, &[ESC_0F, 0x05]),
        "rep" => encode_rep(ops),
        "ret" | "retn" => encode_ret(ops),
        "int" => encode_int(ops, is_64),
        "jmp" | "call" => encode_jmp_call(addr, mnem, ops, is_64),
        "mov" => encode_mov(ops, is_64),
        "movzx" => encode_movx(mnem, 0xb6, 0xb7, ops, is_64),
        "movsx" => encode_movx(mnem, 0xbe, 0xbf, ops, is_64),
        "movsxd" => encode_movsxd(ops, is_64),
        "lea" => encode_lea(ops, is_64),
        "push" => encode_push(ops, is_64),
        "pop" => encode_pop(ops, is_64),
        "add" => encode_alu(mnem, 0x00, 0, ops, is_64),
        "or" => encode_alu(mnem, 0x08, 1, ops, is_64),
        "adc" => encode_alu(mnem, 0x10, 2, ops, is_64),
        "sbb" => encode_alu(mnem, 0x18, 3, ops, is_64),
        "and" => encode_alu(mnem, 0x20, 4, ops, is_64),
        "sub" => encode_alu(mnem, 0x28, 5, ops, is_64),
        "xor" => encode_alu(mnem, 0x30, 6, ops, is_64),
        "cmp" => encode_alu(mnem, 0x38, 7, ops, is_64),
        "test" => encode_test(ops, is_64),
        "rol" => encode_shift(mnem, 0, ops, is_64),
        "ror" => encode_shift(mnem, 1, ops, is_64),
        "rcl" => encode_shift(mnem, 2, ops, is_64),
        "rcr" => encode_shift(mnem, 3, ops, is_64),
        "shl" | "sal" => encode_shift(mnem, 4, ops, is_64),
        "shr" => encode_shift(mnem, 5, ops, is_64),
        "sar" => encode_shift(mnem, 7, ops, is_64),
        "inc" => encode_unary(mnem, 0xfe, 0xff, 0, ops, is_64),
        "dec" => encode_unary(mnem, 0xfe, 0xff, 1, ops, is_64),
        "not" => encode_unary(mnem, 0xf6, 0xf7, 2, ops, is_64),
        "neg" => encode_unary(mnem, 0xf6, 0xf7, 3, ops, is_64),
        "mul" => encode_unary(mnem, 0xf6, 0xf7, 4, ops, is_64),
        "div" => encode_unary(mnem, 0xf6, 0xf7, 6, ops, is_64),
        "idiv" => encode_unary(mnem, 0xf6, 0xf7, 7, ops, is_64),
        "imul" => encode_imul(ops, is_64),
        "xchg" => encode_xchg(ops, is_64),
        other => Err(asm_err(format!(
            "unsupported {} instruction `{other}`",
            arch_name(is_64)
        ))),
    }
}

fn nullary(mnem: &str, ops: &[&str], bytes: &[u8]) -> Result<Vec<u8>, SleighError> {
    require_arity(mnem, ops, 0)?;
    Ok(bytes.to_vec())
}

fn encode_rep(ops: &[&str]) -> Result<Vec<u8>, SleighError> {
    require_arity("rep", ops, 1)?;
    match ops[0].to_ascii_lowercase().as_str() {
        "movsb" => Ok(vec![PFX_REP, 0xa4]),
        "stosb" => Ok(vec![PFX_REP, 0xaa]),
        "movsd" => Ok(vec![PFX_REP, 0xa5]),
        "stosd" => Ok(vec![PFX_REP, 0xab]),
        other => Err(asm_err(format!("unsupported `rep {other}`"))),
    }
}

fn encode_ret(ops: &[&str]) -> Result<Vec<u8>, SleighError> {
    if ops.is_empty() {
        return Ok(vec![0xc3]);
    }
    require_arity("ret", ops, 1)?;
    let v = parse_imm_i128(ops[0])?;
    if !(0..=U16_MAX).contains(&v) {
        return Err(asm_err(format!("`ret` immediate `{}` out of u16", ops[0])));
    }
    let mut out = vec![0xc2];
    out.extend_from_slice(&(v as u16).to_le_bytes());
    Ok(out)
}

fn encode_int(ops: &[&str], is_64: bool) -> Result<Vec<u8>, SleighError> {
    require_arity("int", ops, 1)?;
    let v = parse_imm_i128(ops[0])?;
    if v == INT3_VEC {
        Ok(vec![0xcc])
    } else if (0..=U8_MAX).contains(&v) {
        Ok(vec![0xcd, v as u8])
    } else {
        Err(asm_err(format!(
            "{} int vector `{}` out of range",
            arch_name(is_64),
            ops[0]
        )))
    }
}

fn encode_jcc(
    addr: u64,
    mnem: &str,
    cc: u8,
    ops: &[&str],
    is_64: bool,
) -> Result<Vec<u8>, SleighError> {
    require_arity(mnem, ops, 1)?;
    let target = parse_target_u64(ops[0])?;
    if !is_64 {
        let from32 = super::require_u32_addr(addr, "x86 pc")?;
        let to32 = super::require_u32_addr(target, "x86 branch target")?;
        let diff8 = to32.wrapping_sub(from32.wrapping_add(JCC8_LEN as u32)) as i32;
        if let Ok(r8) = i8::try_from(diff8) {
            return Ok(vec![0x70 | cc, r8 as u8]);
        }
        let rel32 = to32.wrapping_sub(from32.wrapping_add(JCC32_LEN as u32)) as i32;
        let mut out = vec![ESC_0F, 0x80 | cc];
        out.extend_from_slice(&rel32.to_le_bytes());
        return Ok(out);
    }
    if let Some(rel8) = x86_rel8(addr, JCC8_LEN, target) {
        return Ok(vec![0x70 | cc, rel8 as u8]);
    }
    let rel32 = x86_rel32(addr, JCC32_LEN, target).ok_or_else(|| {
        asm_err(format!(
            "{} `{mnem}` target {target:#x} out of rel32 range from {addr:#x}",
            arch_name(is_64)
        ))
    })?;
    let mut out = vec![ESC_0F, 0x80 | cc];
    out.extend_from_slice(&rel32.to_le_bytes());
    Ok(out)
}

fn encode_jmp_call(
    addr: u64,
    mnem: &str,
    ops: &[&str],
    is_64: bool,
) -> Result<Vec<u8>, SleighError> {
    require_arity(mnem, ops, 1)?;
    let sub = if mnem == "jmp" { 4u8 } else { 2 };
    let exp_w = if is_64 { W64 } else { W32 };
    if let Some(rm) = parse_rm(ops[0], is_64)? {
        match rm {
            X86Rm::Reg(r) if r.width != exp_w => {
                return Err(asm_err(format!(
                    "{} `{mnem}` indirect reg width mismatch",
                    arch_name(is_64)
                )));
            }
            X86Rm::Mem(m) if m.size.is_some_and(|sz| sz != exp_w) => {
                return Err(asm_err(format!(
                    "{} `{mnem}` indirect memory size mismatch (expected {exp_w} bytes)",
                    arch_name(is_64)
                )));
            }
            _ => {}
        }
        return emit_modrm(is_64, &[0xff], flags_for(W32), sub, rm, &[]);
    }
    let target = parse_target_u64(ops[0])?;
    if !is_64 {
        let from32 = super::require_u32_addr(addr, "x86 pc")?;
        let to32 = super::require_u32_addr(target, "x86 target")?;
        if mnem == "jmp" {
            let diff8 = to32.wrapping_sub(from32.wrapping_add(JMP8_LEN as u32)) as i32;
            if let Ok(r8) = i8::try_from(diff8) {
                return Ok(vec![0xeb, r8 as u8]);
            }
        }
        let rel = to32.wrapping_sub(from32.wrapping_add(JMP32_LEN as u32)) as i32;
        let mut out = vec![if mnem == "jmp" { 0xe9 } else { 0xe8 }];
        out.extend_from_slice(&rel.to_le_bytes());
        return Ok(out);
    }
    if mnem == "jmp"
        && let Some(rel8) = x86_rel8(addr, JMP8_LEN, target)
    {
        return Ok(vec![0xeb, rel8 as u8]);
    }
    let rel = x86_rel32(addr, JMP32_LEN, target).ok_or_else(|| {
        asm_err(format!(
            "{} `{mnem}` target {target:#x} out of rel32 range from {addr:#x}",
            arch_name(is_64)
        ))
    })?;
    let mut out = vec![if mnem == "jmp" { 0xe9 } else { 0xe8 }];
    out.extend_from_slice(&rel.to_le_bytes());
    Ok(out)
}

fn encode_mov(ops: &[&str], is_64: bool) -> Result<Vec<u8>, SleighError> {
    require_arity("mov", ops, 2)?;
    let dst = parse_rm(ops[0], is_64)?
        .ok_or_else(|| asm_err(format!("`mov` invalid dest `{}`", ops[0])))?;
    if let Some(src) = parse_rm(ops[1], is_64)? {
        return req_rm_pair("mov", dst, src, is_64, (0x88, 0x89), (0x8a, 0x8b));
    }
    match dst {
        X86Rm::Reg(d) => {
            let mut out = Vec::with_capacity(10);
            if d.width == W16 {
                out.push(PFX_16);
            }
            let rex = (if d.width == W64 { REX_W } else { REX_BASE }) | (d.code >> 3);
            if d.needs_rex || rex != REX_BASE {
                out.push(rex);
            }
            out.push((if d.width == W8 { 0xb0 } else { 0xb8 }) + (d.code & REG_MASK));
            if d.width == W64 {
                out.extend_from_slice(&parse_imm_u64_bits(ops[1])?.to_le_bytes());
            } else {
                out.extend_from_slice(&check_imm(
                    parse_imm_i128(ops[1])?,
                    d.width as usize,
                    "mov",
                )?);
            }
            Ok(out)
        }
        X86Rm::Mem(m) => {
            let w = m
                .size
                .ok_or_else(|| asm_err("`mov mem, imm` requires size qualifier"))?;
            let raw = parse_imm_i128(ops[1])?;
            let imm = if w == W64 {
                i32::try_from(raw)
                    .map(|v| v.to_le_bytes().to_vec())
                    .map_err(|_err| asm_err("`mov qword mem, imm` requires i32"))?
            } else {
                check_imm(raw, w as usize, "mov")?
            };
            let op = if w == W8 { 0xc6 } else { 0xc7 };
            emit_modrm(is_64, &[op], flags_for(w), 0, dst, &imm)
        }
    }
}

fn encode_movx(
    mnem: &str,
    op8: u8,
    op16: u8,
    ops: &[&str],
    is_64: bool,
) -> Result<Vec<u8>, SleighError> {
    require_arity(mnem, ops, 2)?;
    let dst = parse_x86_reg(ops[0], is_64)
        .filter(|r| r.width >= W16)
        .ok_or_else(|| asm_err(format!("`{mnem}` dest must be r16/r32/r64")))?;
    let src = parse_rm(ops[1], is_64)?
        .ok_or_else(|| asm_err(format!("`{mnem}` invalid src `{}`", ops[1])))?;
    let sw = rm_width(src, mnem)?;
    let op = match sw {
        W8 => op8,
        W16 if dst.width >= W32 => op16,
        _ => return Err(asm_err(format!("`{mnem}` invalid width conversion"))),
    };
    emit_modrm(
        is_64,
        &[ESC_0F, op],
        flags_for(dst.width),
        dst.code,
        src,
        &[],
    )
}

fn encode_movsxd(ops: &[&str], is_64: bool) -> Result<Vec<u8>, SleighError> {
    if !is_64 {
        return Err(asm_err("`movsxd` requires x86_64"));
    }
    require_arity("movsxd", ops, 2)?;
    let dst = parse_x86_reg(ops[0], true)
        .filter(|r| r.width == W64)
        .ok_or_else(|| asm_err("`movsxd` dest must be r64"))?;
    let src = parse_rm(ops[1], true)?.ok_or_else(|| asm_err("`movsxd` invalid src"))?;
    match src {
        X86Rm::Reg(r) if r.width != W32 => return Err(asm_err("`movsxd` src must be r32")),
        X86Rm::Mem(m) if m.size.is_some_and(|s| s != W32) => {
            return Err(asm_err("`movsxd` src must be dword"));
        }
        _ => {}
    }
    emit_modrm(true, &[0x63], flags_for(W64), dst.code, src, &[])
}

fn encode_lea(ops: &[&str], is_64: bool) -> Result<Vec<u8>, SleighError> {
    require_arity("lea", ops, 2)?;
    let dst = parse_x86_reg(ops[0], is_64)
        .filter(|r| r.width >= W16)
        .ok_or_else(|| asm_err("`lea` dest must be r16/r32/r64"))?;
    let mem = parse_x86_mem(ops[1], is_64)?.ok_or_else(|| asm_err("`lea` src must be mem"))?;
    emit_modrm(
        is_64,
        &[0x8d],
        flags_for(dst.width),
        dst.code,
        X86Rm::Mem(mem),
        &[],
    )
}

fn encode_push_pop_reg(mnem: &str, base_op: u8, r: X86Reg, dw: u8) -> Result<Vec<u8>, SleighError> {
    if r.width != dw && r.width != W16 {
        return Err(asm_err(format!(
            "`{mnem}` unsupported reg width {}",
            r.width
        )));
    }
    let mut out = Vec::with_capacity(3);
    if r.width == W16 {
        out.push(PFX_16);
    }
    if r.code >= REG_EXT {
        out.push(REX_BASE | REX_B);
    }
    out.push(base_op + (r.code & REG_MASK));
    Ok(out)
}

fn check_stack_mem_width(mnem: &str, m: X86Mem, is_64: bool) -> Result<u8, SleighError> {
    let dw = if is_64 { W64 } else { W32 };
    match m.size {
        None => Ok(W32),
        Some(W16) => Ok(W16),
        Some(sz) if sz == dw => Ok(W32),
        Some(other) => Err(asm_err(format!(
            "{} `{mnem}` invalid memory size {other} byte(s) (expected 2 or {dw})",
            arch_name(is_64)
        ))),
    }
}

fn encode_push(ops: &[&str], is_64: bool) -> Result<Vec<u8>, SleighError> {
    require_arity("push", ops, 1)?;
    let dw = if is_64 { W64 } else { W32 };
    if let Some(r) = parse_x86_reg(ops[0], is_64) {
        return encode_push_pop_reg("push", 0x50, r, dw);
    }
    if let Some(m) = parse_x86_mem(ops[0], is_64)? {
        let w = check_stack_mem_width("push", m, is_64)?;
        return emit_modrm(is_64, &[0xff], flags_for(w), 6, X86Rm::Mem(m), &[]);
    }
    let imm = parse_imm_i128(ops[0])?;
    if let Ok(v8) = i8::try_from(imm) {
        Ok(vec![0x6a, v8 as u8])
    } else if !is_64 && (0..=U32_MAX).contains(&imm) {
        let mut out = vec![0x68];
        out.extend_from_slice(&(imm as u32).to_le_bytes());
        Ok(out)
    } else if let Ok(v32) = i32::try_from(imm) {
        let mut out = vec![0x68];
        out.extend_from_slice(&v32.to_le_bytes());
        Ok(out)
    } else {
        Err(asm_err(format!("`push` imm `{}` out of i32", ops[0])))
    }
}

fn encode_pop(ops: &[&str], is_64: bool) -> Result<Vec<u8>, SleighError> {
    require_arity("pop", ops, 1)?;
    let dw = if is_64 { W64 } else { W32 };
    if let Some(r) = parse_x86_reg(ops[0], is_64) {
        return encode_push_pop_reg("pop", 0x58, r, dw);
    }
    if let Some(m) = parse_x86_mem(ops[0], is_64)? {
        let w = check_stack_mem_width("pop", m, is_64)?;
        return emit_modrm(is_64, &[0x8f], flags_for(w), 0, X86Rm::Mem(m), &[]);
    }
    Err(asm_err(format!("`pop` invalid operand `{}`", ops[0])))
}

fn encode_alu(
    mnem: &str,
    base: u8,
    sub: u8,
    ops: &[&str],
    is_64: bool,
) -> Result<Vec<u8>, SleighError> {
    require_arity(mnem, ops, 2)?;
    let dst = parse_rm(ops[0], is_64)?
        .ok_or_else(|| asm_err(format!("`{mnem}` invalid dest `{}`", ops[0])))?;
    if let Some(src) = parse_rm(ops[1], is_64)? {
        return req_rm_pair(
            mnem,
            dst,
            src,
            is_64,
            (base, base + 1),
            (base + 2, base + 3),
        );
    }
    let w = rm_width(dst, mnem)?;
    let imm = parse_imm_i128(ops[1])?;
    if w == W8 {
        let b = check_imm(imm, 1, mnem)?;
        emit_modrm(is_64, &[0x80], flags_for(W8), sub, dst, &b)
    } else if let Ok(v8) = i8::try_from(imm) {
        emit_modrm(is_64, &[0x83], flags_for(w), sub, dst, &[v8 as u8])
    } else if w == W16 {
        let b = check_imm(imm, 2, mnem)?;
        emit_modrm(is_64, &[0x81], flags_for(W16), sub, dst, &b)
    } else {
        let b = if w == W64 {
            i32::try_from(imm)
                .map(|v| v.to_le_bytes().to_vec())
                .map_err(|_err| asm_err(format!("`{mnem}` imm `{}` out of i32", ops[1])))?
        } else {
            check_imm(imm, 4, mnem)?
        };
        emit_modrm(is_64, &[0x81], flags_for(w), sub, dst, &b)
    }
}

fn encode_test(ops: &[&str], is_64: bool) -> Result<Vec<u8>, SleighError> {
    require_arity("test", ops, 2)?;
    let dst = parse_rm(ops[0], is_64)?.ok_or_else(|| asm_err("`test` invalid operand"))?;
    if let Some(src) = parse_x86_reg(ops[1], is_64) {
        match dst {
            X86Rm::Reg(d) if d.width != src.width => return Err(asm_err("`test` width mismatch")),
            X86Rm::Mem(m) if m.size.is_some_and(|s| s != src.width) => {
                return Err(asm_err("`test` width mismatch"));
            }
            _ => {}
        }
        let op = if src.width == W8 { 0x84 } else { 0x85 };
        return emit_modrm(
            is_64,
            &[op],
            flags_with_reg(src.width, src),
            src.code,
            dst,
            &[],
        );
    }
    let w = rm_width(dst, "test")?;
    let raw = parse_imm_i128(ops[1])?;
    let imm = if w == W64 {
        i32::try_from(raw)
            .map(|v| v.to_le_bytes().to_vec())
            .map_err(|_err| asm_err("`test` 64-bit imm out of i32"))?
    } else {
        check_imm(raw, w as usize, "test")?
    };
    let op = if w == W8 { 0xf6 } else { 0xf7 };
    emit_modrm(is_64, &[op], flags_for(w), 0, dst, &imm)
}

fn encode_shift(mnem: &str, sub: u8, ops: &[&str], is_64: bool) -> Result<Vec<u8>, SleighError> {
    require_arity(mnem, ops, 2)?;
    let dst = parse_rm(ops[0], is_64)?.ok_or_else(|| asm_err(format!("`{mnem}` invalid op")))?;
    let w = rm_width(dst, mnem)?;
    if let Some(r) = parse_x86_reg(ops[1], is_64) {
        if r.width == W8 && r.code == REG_CL {
            let op = if w == W8 { 0xd2 } else { 0xd3 };
            return emit_modrm(is_64, &[op], flags_for(w), sub, dst, &[]);
        }
        return Err(asm_err(format!("`{mnem}` count register must be `cl`")));
    }
    let cnt = parse_imm_i128(ops[1])?;
    if !(0..=U8_MAX).contains(&cnt) {
        return Err(asm_err(format!("`{mnem}` shift count `{cnt}` out of u8")));
    }
    if cnt == 1 {
        let op = if w == W8 { 0xd0 } else { 0xd1 };
        emit_modrm(is_64, &[op], flags_for(w), sub, dst, &[])
    } else {
        let op = if w == W8 { 0xc0 } else { 0xc1 };
        emit_modrm(is_64, &[op], flags_for(w), sub, dst, &[cnt as u8])
    }
}

fn encode_unary(
    mnem: &str,
    op8: u8,
    opw: u8,
    sub: u8,
    ops: &[&str],
    is_64: bool,
) -> Result<Vec<u8>, SleighError> {
    require_arity(mnem, ops, 1)?;
    let dst = parse_rm(ops[0], is_64)?.ok_or_else(|| asm_err(format!("`{mnem}` invalid op")))?;
    let w = rm_width(dst, mnem)?;
    let op = if w == W8 { op8 } else { opw };
    emit_modrm(is_64, &[op], flags_for(w), sub, dst, &[])
}

fn encode_imul(ops: &[&str], is_64: bool) -> Result<Vec<u8>, SleighError> {
    if ops.len() == 1 {
        return encode_unary("imul", 0xf6, 0xf7, 5, ops, is_64);
    }
    if ops.len() != 2 && ops.len() != 3 {
        return Err(asm_err("`imul` expects 1, 2, or 3 operands"));
    }
    let dst = parse_x86_reg(ops[0], is_64)
        .filter(|r| r.width >= W16)
        .ok_or_else(|| asm_err("`imul` dest must be r16/r32/r64"))?;
    let src = parse_rm(ops[1], is_64)?.ok_or_else(|| asm_err("`imul` invalid src"))?;
    match src {
        X86Rm::Reg(s) if s.width != dst.width => return Err(asm_err("`imul` width mismatch")),
        X86Rm::Mem(m) if m.size.is_some_and(|s| s != dst.width) => {
            return Err(asm_err("`imul` width mismatch"));
        }
        _ => {}
    }
    if ops.len() == 2 {
        return emit_modrm(
            is_64,
            &[ESC_0F, 0xaf],
            flags_for(dst.width),
            dst.code,
            src,
            &[],
        );
    }
    let imm = parse_imm_i128(ops[2])?;
    if let Ok(v8) = i8::try_from(imm) {
        emit_modrm(
            is_64,
            &[0x6b],
            flags_for(dst.width),
            dst.code,
            src,
            &[v8 as u8],
        )
    } else if dst.width == W16 {
        let b = check_imm(imm, 2, "imul")?;
        emit_modrm(is_64, &[0x69], flags_for(W16), dst.code, src, &b)
    } else if dst.width == W32 {
        let b = check_imm(imm, 4, "imul")?;
        emit_modrm(is_64, &[0x69], flags_for(W32), dst.code, src, &b)
    } else {
        let v32 = i32::try_from(imm).map_err(|_err| asm_err("`imul` imm out of i32"))?;
        emit_modrm(
            is_64,
            &[0x69],
            flags_for(dst.width),
            dst.code,
            src,
            &v32.to_le_bytes(),
        )
    }
}

fn encode_cmov(mnem: &str, cc: u8, ops: &[&str], is_64: bool) -> Result<Vec<u8>, SleighError> {
    require_arity(mnem, ops, 2)?;
    let dst = parse_x86_reg(ops[0], is_64)
        .filter(|r| r.width >= W16)
        .ok_or_else(|| asm_err(format!("`{mnem}` dest must be r16/r32/r64")))?;
    let src = parse_rm(ops[1], is_64)?.ok_or_else(|| asm_err(format!("`{mnem}` invalid src")))?;
    match src {
        X86Rm::Reg(s) if s.width != dst.width => {
            return Err(asm_err(format!("`{mnem}` operand width mismatch")));
        }
        X86Rm::Mem(m) if m.size.is_some_and(|s| s != dst.width) => {
            return Err(asm_err(format!("`{mnem}` memory width mismatch")));
        }
        _ => {}
    }
    emit_modrm(
        is_64,
        &[ESC_0F, 0x40 | cc],
        flags_for(dst.width),
        dst.code,
        src,
        &[],
    )
}

fn encode_setcc(mnem: &str, cc: u8, ops: &[&str], is_64: bool) -> Result<Vec<u8>, SleighError> {
    require_arity(mnem, ops, 1)?;
    let dst = parse_rm(ops[0], is_64)?.ok_or_else(|| asm_err(format!("`{mnem}` invalid op")))?;
    match dst {
        X86Rm::Reg(r) if r.width != W8 => return Err(asm_err(format!("`{mnem}` requires r/m8"))),
        X86Rm::Mem(m) if m.size.is_some_and(|s| s != W8) => {
            return Err(asm_err(format!("`{mnem}` requires byte ptr")));
        }
        _ => {}
    }
    emit_modrm(is_64, &[ESC_0F, 0x90 | cc], flags_for(W8), 0, dst, &[])
}

fn encode_xchg(ops: &[&str], is_64: bool) -> Result<Vec<u8>, SleighError> {
    require_arity("xchg", ops, 2)?;
    let a = parse_rm(ops[0], is_64)?.ok_or_else(|| asm_err("`xchg` invalid first operand"))?;
    let b = parse_rm(ops[1], is_64)?.ok_or_else(|| asm_err("`xchg` invalid second operand"))?;
    if let (X86Rm::Reg(ra), X86Rm::Reg(rb)) = (a, b) {
        if ra.width != rb.width {
            return Err(asm_err("`xchg` width mismatch"));
        }
        if ra.width >= W16 && (ra.code == REG_AX || rb.code == REG_AX) && ra.code != rb.code {
            let other = if ra.code == REG_AX { rb } else { ra };
            let mut out = Vec::with_capacity(3);
            if other.width == W16 {
                out.push(PFX_16);
            }
            let rex = (if other.width == W64 { REX_W } else { REX_BASE }) | (other.code >> 3);
            if rex != REX_BASE {
                out.push(rex);
            }
            out.push(0x90 + (other.code & REG_MASK));
            return Ok(out);
        }
    }
    req_rm_pair("xchg", a, b, is_64, (0x86, 0x87), (0x86, 0x87))
}

//! Tier-1 encoder for AArch64 (A64) little-endian instructions.

use crate::error::SleighError;

use super::{
    asm_err, parse_imm_i128, parse_imm_u64_bits, parse_target_u64, require_align, require_arity,
    signed_diff,
};

const A64_ALIGN: u64 = 4;
const A64_REG_ZR_OR_SP: u32 = 31;
const A64_B_RANGE: i128 = 1 << 27;
const A64_BCOND_RANGE: i128 = 1 << 20;
const A64_TBZ_RANGE: i128 = 1 << 15;
const A64_ADR_RANGE: i128 = 1 << 20;
const A64_ADRP_PAGE_SHIFT: u32 = 12;
const A64_ADRP_PAGE_MASK: u64 = !0xfff;
const A64_IMM12_MAX: i128 = 0xfff;
const A64_SIMM9_MIN: i128 = -256;
const A64_SIMM9_MAX: i128 = 255;
const A64_SIMM7_MIN: i128 = -64;
const A64_SIMM7_MAX: i128 = 63;
const A64_UIMM12_MAX: u64 = 0xfff;
const U16_MAX_I128: i128 = 0xffff;
const U32_MAX_I128: i128 = 0xffff_ffff;
const SF_SHIFT: u32 = 31;

#[derive(Clone, Copy, Debug)]
struct A64Reg {
    idx: u32,
    is_64: bool,
}

fn parse_reg_zr(name: &str) -> Option<A64Reg> {
    let lower = name.trim().to_ascii_lowercase();
    match lower.as_str() {
        "fp" => Some(A64Reg {
            idx: 29,
            is_64: true,
        }),
        "lr" => Some(A64Reg {
            idx: 30,
            is_64: true,
        }),
        "xzr" => Some(A64Reg {
            idx: A64_REG_ZR_OR_SP,
            is_64: true,
        }),
        "wzr" => Some(A64Reg {
            idx: A64_REG_ZR_OR_SP,
            is_64: false,
        }),
        _ => parse_numbered_reg(&lower),
    }
}

fn parse_reg_sp(name: &str) -> Option<A64Reg> {
    let lower = name.trim().to_ascii_lowercase();
    match lower.as_str() {
        "sp" => Some(A64Reg {
            idx: A64_REG_ZR_OR_SP,
            is_64: true,
        }),
        "wsp" => Some(A64Reg {
            idx: A64_REG_ZR_OR_SP,
            is_64: false,
        }),
        "fp" => Some(A64Reg {
            idx: 29,
            is_64: true,
        }),
        "lr" => Some(A64Reg {
            idx: 30,
            is_64: true,
        }),
        _ => parse_numbered_reg(&lower),
    }
}

fn parse_numbered_reg(lower: &str) -> Option<A64Reg> {
    let (rest, is_64) = if let Some(r) = lower.strip_prefix('x') {
        (r, true)
    } else {
        (lower.strip_prefix('w')?, false)
    };
    let n: u32 = match rest.parse() {
        Ok(v) => v,
        Err(_err) => return None,
    };
    (n <= 30).then_some(A64Reg { idx: n, is_64 })
}

fn cond_code(cond: &str) -> Option<u32> {
    Some(match cond {
        "eq" => 0,
        "ne" => 1,
        "cs" | "hs" => 2,
        "cc" | "lo" => 3,
        "mi" => 4,
        "pl" => 5,
        "vs" => 6,
        "vc" => 7,
        "hi" => 8,
        "ls" => 9,
        "ge" => 10,
        "lt" => 11,
        "gt" => 12,
        "le" => 13,
        "al" => 14,
        _ => return None,
    })
}

#[derive(Clone, Copy, Debug)]
enum AddrMode {
    Unsigned(i128),
    PreIndex(i128),
    PostIndex(i128),
}

struct A64Mem {
    base: u32,
    mode: AddrMode,
}

fn parse_a64_mem(ops: &[&str], start: usize) -> Result<A64Mem, SleighError> {
    let rest = ops.get(start..).unwrap_or(&[]);
    if rest.is_empty() {
        return Err(asm_err("missing aarch64 memory operand"));
    }
    if rest.len() == 2 && rest[0].starts_with('[') && rest[0].ends_with(']') {
        let base_str = &rest[0][1..rest[0].len() - 1];
        let base = parse_reg_sp(base_str)
            .filter(|r| r.is_64)
            .ok_or_else(|| asm_err(format!("invalid aarch64 base register `{base_str}`")))?;
        let imm = parse_imm_i128(rest[1])?;
        return Ok(A64Mem {
            base: base.idx,
            mode: AddrMode::PostIndex(imm),
        });
    }
    if rest.len() != 1 {
        return Err(asm_err("malformed aarch64 memory operand"));
    }
    let raw = rest[0].trim();
    let (inner, is_pre) = if let Some(s) = raw.strip_suffix("]!") {
        (s.strip_prefix('['), true)
    } else if let Some(s) = raw.strip_suffix(']') {
        (s.strip_prefix('['), false)
    } else {
        (None, false)
    };
    let inner =
        inner.ok_or_else(|| asm_err(format!("malformed aarch64 memory operand `{raw}`")))?;
    let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
    if parts.is_empty() || parts.len() > 2 {
        return Err(asm_err(format!("malformed aarch64 memory operand `{raw}`")));
    }
    let base = parse_reg_sp(parts[0])
        .filter(|r| r.is_64)
        .ok_or_else(|| asm_err(format!("invalid aarch64 base register `{}`", parts[0])))?;
    let imm = if parts.len() == 2 {
        parse_imm_i128(parts[1])?
    } else {
        0
    };
    let mode = if is_pre {
        AddrMode::PreIndex(imm)
    } else {
        AddrMode::Unsigned(imm)
    };
    Ok(A64Mem {
        base: base.idx,
        mode,
    })
}

fn word_bytes(word: u32) -> Vec<u8> {
    word.to_le_bytes().to_vec()
}

/// Encode a single AArch64 instruction at `addr`.
pub(super) fn encode_aarch64(addr: u64, mnem: &str, ops: &[&str]) -> Result<Vec<u8>, SleighError> {
    if let Some(cond) = mnem.strip_prefix("b.")
        && let Some(cc) = cond_code(cond)
    {
        require_arity(mnem, ops, 1)?;
        let target = parse_target_u64(ops[0])?;
        require_align(addr, A64_ALIGN, "aarch64 pc")?;
        require_align(target, A64_ALIGN, "aarch64 branch target")?;
        let diff = signed_diff(target, addr);
        if !(-A64_BCOND_RANGE..A64_BCOND_RANGE).contains(&diff) {
            return Err(asm_err(format!(
                "aarch64 `{mnem}` target {target:#x} out of +/-1 MiB range from {addr:#x}"
            )));
        }
        let imm19 = ((diff >> 2) as u32) & 0x7_ffff;
        return Ok(word_bytes(0x5400_0000 | (imm19 << 5) | cc));
    }

    match mnem {
        "nop" => {
            require_arity(mnem, ops, 0)?;
            Ok(word_bytes(0xd503_201f))
        }
        "trap" => {
            require_arity(mnem, ops, 0)?;
            Ok(word_bytes(0xd420_0000))
        }
        "ret" => encode_ret(ops),
        "brk" => encode_imm16_sys(mnem, 0xd420_0000, ops),
        "svc" => encode_imm16_sys(mnem, 0xd400_0001, ops),
        "br" | "blr" => encode_br(mnem, ops),
        "b" | "jmp" | "bl" | "call" => encode_b_bl(addr, mnem, ops),
        "cbz" | "cbnz" => encode_cbz(addr, mnem, ops),
        "tbz" | "tbnz" => encode_tbz(addr, mnem, ops),
        "adr" | "adrp" => encode_adr(addr, mnem, ops),
        "mov" => encode_mov(ops),
        "movz" => encode_move_wide(mnem, 0x5280_0000, ops, true),
        "movn" => encode_move_wide(mnem, 0x1280_0000, ops, false),
        "movk" => encode_move_wide(mnem, 0x7280_0000, ops, false),
        "mvn" => encode_unary_zr(mnem, 0x2a20_03e0, ops),
        "neg" => encode_unary_zr(mnem, 0x4b00_03e0, ops),
        "add" => encode_add_sub(mnem, false, false, ops),
        "adds" => encode_add_sub(mnem, false, true, ops),
        "sub" => encode_add_sub(mnem, true, false, ops),
        "subs" => encode_add_sub(mnem, true, true, ops),
        "cmp" => encode_cmp_cmn(mnem, true, ops),
        "cmn" => encode_cmp_cmn(mnem, false, ops),
        "and" => encode_logic(mnem, 0, false, ops),
        "bic" => encode_logic(mnem, 0, true, ops),
        "orr" => encode_logic(mnem, 1, false, ops),
        "orn" => encode_logic(mnem, 1, true, ops),
        "eor" => encode_logic(mnem, 2, false, ops),
        "eon" => encode_logic(mnem, 2, true, ops),
        "ands" => encode_logic(mnem, 3, false, ops),
        "tst" => encode_tst(ops),
        "lsl" | "lsr" | "asr" => encode_shift(mnem, ops),
        "mul" => encode_mul(ops),
        "udiv" => encode_div(mnem, 0x0800, ops),
        "sdiv" => encode_div(mnem, 0x0c00, ops),
        "ldr" => encode_ldr_str(mnem, true, None, ops),
        "str" => encode_ldr_str(mnem, false, None, ops),
        "ldrb" => encode_ldr_str(mnem, true, Some(0), ops),
        "strb" => encode_ldr_str(mnem, false, Some(0), ops),
        "ldrh" => encode_ldr_str(mnem, true, Some(1), ops),
        "strh" => encode_ldr_str(mnem, false, Some(1), ops),
        "ldp" => encode_ldp_stp(mnem, true, ops),
        "stp" => encode_ldp_stp(mnem, false, ops),
        other => Err(asm_err(format!(
            "unsupported aarch64 instruction `{other}`"
        ))),
    }
}

fn encode_ret(ops: &[&str]) -> Result<Vec<u8>, SleighError> {
    if ops.is_empty() {
        return Ok(word_bytes(0xd65f_03c0));
    }
    require_arity("ret", ops, 1)?;
    let r = parse_reg_zr(ops[0])
        .filter(|r| r.is_64 && r.idx < A64_REG_ZR_OR_SP)
        .ok_or_else(|| asm_err("aarch64 `ret` requires x0..x30"))?;
    Ok(word_bytes(0xd65f_0000 | (r.idx << 5)))
}

fn encode_imm16_sys(mnem: &str, base: u32, ops: &[&str]) -> Result<Vec<u8>, SleighError> {
    let imm = if ops.is_empty() {
        0u32
    } else {
        require_arity(mnem, ops, 1)?;
        let v = parse_imm_i128(ops[0])?;
        if !(0..=U16_MAX_I128).contains(&v) {
            return Err(asm_err(format!(
                "aarch64 `{mnem}` imm `{}` out of u16",
                ops[0]
            )));
        }
        v as u32
    };
    Ok(word_bytes(base | (imm << 5)))
}

fn encode_br(mnem: &str, ops: &[&str]) -> Result<Vec<u8>, SleighError> {
    require_arity(mnem, ops, 1)?;
    let r = parse_reg_zr(ops[0])
        .filter(|r| r.is_64 && r.idx < A64_REG_ZR_OR_SP)
        .ok_or_else(|| asm_err(format!("aarch64 `{mnem}` requires x0..x30")))?;
    let base = if mnem == "blr" {
        0xd63f_0000u32
    } else {
        0xd61f_0000
    };
    Ok(word_bytes(base | (r.idx << 5)))
}

fn encode_b_bl(addr: u64, mnem: &str, ops: &[&str]) -> Result<Vec<u8>, SleighError> {
    require_arity(mnem, ops, 1)?;
    let target = parse_target_u64(ops[0])?;
    require_align(addr, A64_ALIGN, "aarch64 pc")?;
    require_align(target, A64_ALIGN, "aarch64 branch target")?;
    let diff = signed_diff(target, addr);
    if !(-A64_B_RANGE..A64_B_RANGE).contains(&diff) {
        return Err(asm_err(format!(
            "aarch64 `{mnem}` target {target:#x} out of +/-128 MiB range from {addr:#x}"
        )));
    }
    let base = if matches!(mnem, "bl" | "call") {
        0x9400_0000u32
    } else {
        0x1400_0000
    };
    let imm26 = ((diff >> 2) as u32) & 0x03ff_ffff;
    Ok(word_bytes(base | imm26))
}

fn encode_cbz(addr: u64, mnem: &str, ops: &[&str]) -> Result<Vec<u8>, SleighError> {
    require_arity(mnem, ops, 2)?;
    let rt = parse_reg_zr(ops[0])
        .ok_or_else(|| asm_err(format!("invalid aarch64 register `{}`", ops[0])))?;
    let target = parse_target_u64(ops[1])?;
    require_align(addr, A64_ALIGN, "aarch64 pc")?;
    require_align(target, A64_ALIGN, "aarch64 branch target")?;
    let diff = signed_diff(target, addr);
    if !(-A64_BCOND_RANGE..A64_BCOND_RANGE).contains(&diff) {
        return Err(asm_err(format!(
            "aarch64 `{mnem}` target out of +/-1 MiB range"
        )));
    }
    let sf = u32::from(rt.is_64) << SF_SHIFT;
    let op = if mnem == "cbnz" { 1u32 << 24 } else { 0 };
    let imm19 = ((diff >> 2) as u32) & 0x7_ffff;
    Ok(word_bytes(sf | 0x3400_0000 | op | (imm19 << 5) | rt.idx))
}

fn encode_tbz(addr: u64, mnem: &str, ops: &[&str]) -> Result<Vec<u8>, SleighError> {
    require_arity(mnem, ops, 3)?;
    let rt = parse_reg_zr(ops[0])
        .ok_or_else(|| asm_err(format!("invalid aarch64 register `{}`", ops[0])))?;
    let bit = parse_imm_i128(ops[1])?;
    let max_bit = if rt.is_64 { 63 } else { 31 };
    if !(0..=max_bit).contains(&bit) {
        return Err(asm_err(format!(
            "aarch64 `{mnem}` bit `{bit}` out of range"
        )));
    }
    let target = parse_target_u64(ops[2])?;
    require_align(addr, A64_ALIGN, "aarch64 pc")?;
    require_align(target, A64_ALIGN, "aarch64 branch target")?;
    let diff = signed_diff(target, addr);
    if !(-A64_TBZ_RANGE..A64_TBZ_RANGE).contains(&diff) {
        return Err(asm_err(format!(
            "aarch64 `{mnem}` target out of +/-32 KiB range"
        )));
    }
    let b = bit as u32;
    let b5 = (b >> 5) & 1;
    let b40 = b & 0x1f;
    let op = if mnem == "tbnz" { 1u32 << 24 } else { 0 };
    let imm14 = ((diff >> 2) as u32) & 0x3fff;
    Ok(word_bytes(
        (b5 << SF_SHIFT) | 0x3600_0000 | op | (b40 << 19) | (imm14 << 5) | rt.idx,
    ))
}

fn encode_adr(addr: u64, mnem: &str, ops: &[&str]) -> Result<Vec<u8>, SleighError> {
    require_arity(mnem, ops, 2)?;
    let rd = parse_reg_zr(ops[0])
        .filter(|r| r.is_64)
        .ok_or_else(|| asm_err(format!("aarch64 `{mnem}` requires 64-bit register")))?;
    let target = parse_target_u64(ops[1])?;
    let is_adrp = mnem == "adrp";
    let diff = if is_adrp {
        signed_diff(target & A64_ADRP_PAGE_MASK, addr & A64_ADRP_PAGE_MASK) >> A64_ADRP_PAGE_SHIFT
    } else {
        signed_diff(target, addr)
    };
    if !(-A64_ADR_RANGE..A64_ADR_RANGE).contains(&diff) {
        return Err(asm_err(format!("aarch64 `{mnem}` target out of range")));
    }
    let u = diff as i64 as u32;
    let immlo = u & 0x3;
    let immhi = (u >> 2) & 0x7_ffff;
    let op = if is_adrp { 1u32 << SF_SHIFT } else { 0 };
    Ok(word_bytes(
        op | (immlo << 29) | 0x1000_0000 | (immhi << 5) | rd.idx,
    ))
}

fn encode_mov(ops: &[&str]) -> Result<Vec<u8>, SleighError> {
    require_arity("mov", ops, 2)?;
    let d_sp =
        ops[0].trim().eq_ignore_ascii_case("sp") || ops[0].trim().eq_ignore_ascii_case("wsp");
    let s_sp =
        ops[1].trim().eq_ignore_ascii_case("sp") || ops[1].trim().eq_ignore_ascii_case("wsp");
    if d_sp || s_sp {
        let rd = parse_reg_sp(ops[0]).ok_or_else(|| asm_err("invalid aarch64 register"))?;
        let rn = parse_reg_sp(ops[1]).ok_or_else(|| asm_err("invalid aarch64 register"))?;
        if rd.is_64 != rn.is_64 {
            return Err(asm_err("aarch64 `mov` requires matching register widths"));
        }
        let sf = u32::from(rd.is_64) << SF_SHIFT;
        return Ok(word_bytes(sf | 0x1100_0000 | (rn.idx << 5) | rd.idx));
    }
    let rd = parse_reg_zr(ops[0])
        .ok_or_else(|| asm_err(format!("invalid aarch64 register `{}`", ops[0])))?;
    if let Some(rm) = parse_reg_zr(ops[1]) {
        if rd.is_64 != rm.is_64 {
            return Err(asm_err("aarch64 `mov` requires matching register widths"));
        }
        let sf = u32::from(rd.is_64) << SF_SHIFT;
        return Ok(word_bytes(sf | 0x2a00_03e0 | (rm.idx << 16) | rd.idx));
    }
    let imm = if rd.is_64 {
        parse_imm_u64_bits(ops[1])?
    } else {
        let raw = parse_imm_i128(ops[1])?;
        if (0..=U32_MAX_I128).contains(&raw) {
            u64::from(raw as u32)
        } else if (i128::from(i32::MIN)..0).contains(&raw) {
            u64::from((raw as i32) as u32)
        } else {
            return Err(asm_err(format!(
                "aarch64 32-bit immediate `{}` out of range",
                ops[1]
            )));
        }
    };
    Ok(encode_mov_imm_seq(rd.idx, rd.is_64, imm))
}

fn encode_mov_imm_seq(rd: u32, is_64: bool, imm: u64) -> Vec<u8> {
    let sf = u32::from(is_64) << SF_SHIFT;
    let chunks = if is_64 { 4usize } else { 2 };
    if imm == 0 {
        return word_bytes(sf | 0x5280_0000 | rd);
    }
    let inv = if is_64 { !imm } else { (!imm) & 0xffff_ffff };
    if inv <= 0xffff {
        return word_bytes(sf | 0x1280_0000 | ((inv as u32) << 5) | rd);
    }
    let mut out = Vec::with_capacity(chunks * 4);
    let mut first = true;
    for hw in 0..chunks {
        let part = ((imm >> (hw * 16)) & 0xffff) as u32;
        if part == 0 {
            continue;
        }
        let opc = if first {
            first = false;
            0x5280_0000u32
        } else {
            0x7280_0000u32
        };
        out.extend_from_slice(&(sf | opc | ((hw as u32) << 21) | (part << 5) | rd).to_le_bytes());
    }
    out
}

fn encode_move_wide(
    mnem: &str,
    opc: u32,
    ops: &[&str],
    allow_prescaled: bool,
) -> Result<Vec<u8>, SleighError> {
    if ops.len() != 2 && ops.len() != 3 {
        return Err(asm_err(format!("aarch64 `{mnem}` expects 2 or 3 operands")));
    }
    let rd = parse_reg_zr(ops[0])
        .ok_or_else(|| asm_err(format!("invalid aarch64 register `{}`", ops[0])))?;
    let sf = u32::from(rd.is_64) << SF_SHIFT;
    let max_hw = if rd.is_64 { 3u32 } else { 1 };
    if ops.len() == 3 {
        let imm = parse_imm_i128(ops[1])?;
        if !(0..=U16_MAX_I128).contains(&imm) {
            return Err(asm_err(format!(
                "aarch64 `{mnem}` immediate `{}` out of u16",
                ops[1]
            )));
        }
        let shift_raw = ops[2].trim().to_ascii_lowercase();
        let shift_arg = shift_raw
            .strip_prefix("lsl")
            .ok_or_else(|| asm_err(format!("aarch64 `{mnem}` expected `lsl #shift`")))?;
        let shift = parse_imm_i128(shift_arg)?;
        if shift < 0 || shift % 16 != 0 || (shift / 16) > i128::from(max_hw) {
            return Err(asm_err(format!("aarch64 `{mnem}` invalid shift `{shift}`")));
        }
        let hw = (shift / 16) as u32;
        return Ok(word_bytes(
            sf | opc | (hw << 21) | ((imm as u32) << 5) | rd.idx,
        ));
    }
    if allow_prescaled {
        let imm = parse_imm_u64_bits(ops[1])?;
        if !rd.is_64 && imm > u64::from(u32::MAX) {
            let raw = parse_imm_i128(ops[1])?;
            if !(i128::from(i32::MIN)..=U32_MAX_I128).contains(&raw) {
                return Err(asm_err(format!(
                    "aarch64 32-bit immediate `{}` out of range",
                    ops[1]
                )));
            }
        }
        let chunks = if rd.is_64 { 4usize } else { 2 };
        let mut found: Option<(u32, u32)> = None;
        for hw in 0..chunks {
            let part = ((imm >> (hw * 16)) & 0xffff) as u32;
            if part != 0 {
                if found.is_some() {
                    return Err(asm_err(format!(
                        "aarch64 `movz` immediate `{}` requires more than one shifted 16-bit chunk",
                        ops[1]
                    )));
                }
                found = Some((hw as u32, part));
            }
        }
        let (hw, part) = found.unwrap_or((0, 0));
        return Ok(word_bytes(sf | opc | (hw << 21) | (part << 5) | rd.idx));
    }
    let imm = parse_imm_i128(ops[1])?;
    if !(0..=U16_MAX_I128).contains(&imm) {
        return Err(asm_err(format!(
            "aarch64 `{mnem}` immediate `{}` out of u16",
            ops[1]
        )));
    }
    Ok(word_bytes(sf | opc | ((imm as u32) << 5) | rd.idx))
}

fn encode_unary_zr(mnem: &str, base: u32, ops: &[&str]) -> Result<Vec<u8>, SleighError> {
    require_arity(mnem, ops, 2)?;
    let rd = parse_reg_zr(ops[0]).ok_or_else(|| asm_err("invalid aarch64 register"))?;
    let rm = parse_reg_zr(ops[1]).ok_or_else(|| asm_err("invalid aarch64 register"))?;
    if rd.is_64 != rm.is_64 {
        return Err(asm_err(format!(
            "aarch64 `{mnem}` requires matching widths"
        )));
    }
    let sf = u32::from(rd.is_64) << SF_SHIFT;
    Ok(word_bytes(sf | base | (rm.idx << 16) | rd.idx))
}

fn encode_add_sub(
    mnem: &str,
    is_sub: bool,
    set_flags: bool,
    ops: &[&str],
) -> Result<Vec<u8>, SleighError> {
    require_arity(mnem, ops, 3)?;
    let op_bit = u32::from(is_sub) << 30;
    let s_bit = u32::from(set_flags) << 29;
    if let Some(rm) = parse_reg_zr(ops[2]) {
        let rd = parse_reg_zr(ops[0]).ok_or_else(|| asm_err("invalid aarch64 register"))?;
        let rn = parse_reg_zr(ops[1]).ok_or_else(|| asm_err("invalid aarch64 register"))?;
        if rd.is_64 != rn.is_64 || rd.is_64 != rm.is_64 {
            return Err(asm_err(format!(
                "aarch64 `{mnem}` requires matching register widths"
            )));
        }
        let sf = u32::from(rd.is_64) << SF_SHIFT;
        Ok(word_bytes(
            sf | op_bit | s_bit | 0x0b00_0000 | (rm.idx << 16) | (rn.idx << 5) | rd.idx,
        ))
    } else {
        let rd = if set_flags {
            parse_reg_zr(ops[0])
        } else {
            parse_reg_sp(ops[0])
        }
        .ok_or_else(|| asm_err("invalid aarch64 register"))?;
        let rn = parse_reg_sp(ops[1]).ok_or_else(|| asm_err("invalid aarch64 register"))?;
        if rd.is_64 != rn.is_64 {
            return Err(asm_err(format!(
                "aarch64 `{mnem}` requires matching register widths"
            )));
        }
        let imm = parse_imm_i128(ops[2])?;
        if !(0..=A64_IMM12_MAX).contains(&imm) {
            return Err(asm_err(format!(
                "aarch64 `{mnem}` immediate `{}` out of 0..=0xfff",
                ops[2]
            )));
        }
        let sf = u32::from(rd.is_64) << SF_SHIFT;
        Ok(word_bytes(
            sf | op_bit | s_bit | 0x1100_0000 | ((imm as u32) << 10) | (rn.idx << 5) | rd.idx,
        ))
    }
}

fn encode_cmp_cmn(mnem: &str, is_sub: bool, ops: &[&str]) -> Result<Vec<u8>, SleighError> {
    require_arity(mnem, ops, 2)?;
    let zr = if ops[0].trim().to_ascii_lowercase().starts_with('w') {
        "wzr"
    } else {
        "xzr"
    };
    encode_add_sub(mnem, is_sub, true, &[zr, ops[0], ops[1]])
}

fn encode_logic(mnem: &str, opc: u32, invert: bool, ops: &[&str]) -> Result<Vec<u8>, SleighError> {
    require_arity(mnem, ops, 3)?;
    let rd = parse_reg_zr(ops[0]).ok_or_else(|| asm_err("invalid aarch64 register"))?;
    let rn = parse_reg_zr(ops[1]).ok_or_else(|| asm_err("invalid aarch64 register"))?;
    let rm = parse_reg_zr(ops[2]).ok_or_else(|| asm_err("invalid aarch64 register"))?;
    if rd.is_64 != rn.is_64 || rd.is_64 != rm.is_64 {
        return Err(asm_err(format!(
            "aarch64 `{mnem}` requires matching register widths"
        )));
    }
    let sf = u32::from(rd.is_64) << SF_SHIFT;
    let n_bit = u32::from(invert) << 21;
    Ok(word_bytes(
        sf | (opc << 29) | 0x0a00_0000 | n_bit | (rm.idx << 16) | (rn.idx << 5) | rd.idx,
    ))
}

fn encode_tst(ops: &[&str]) -> Result<Vec<u8>, SleighError> {
    require_arity("tst", ops, 2)?;
    let zr = if ops[0].trim().to_ascii_lowercase().starts_with('w') {
        "wzr"
    } else {
        "xzr"
    };
    encode_logic("tst", 3, false, &[zr, ops[0], ops[1]])
}

fn encode_shift(mnem: &str, ops: &[&str]) -> Result<Vec<u8>, SleighError> {
    require_arity(mnem, ops, 3)?;
    let rd = parse_reg_zr(ops[0]).ok_or_else(|| asm_err("invalid aarch64 register"))?;
    let rn = parse_reg_zr(ops[1]).ok_or_else(|| asm_err("invalid aarch64 register"))?;
    if rd.is_64 != rn.is_64 {
        return Err(asm_err(format!(
            "aarch64 `{mnem}` requires matching widths"
        )));
    }
    let sf = u32::from(rd.is_64) << SF_SHIFT;
    if let Some(rm) = parse_reg_zr(ops[2]) {
        if rm.is_64 != rd.is_64 {
            return Err(asm_err(format!(
                "aarch64 `{mnem}` requires matching widths"
            )));
        }
        let op2 = match mnem {
            "lsl" => 0x2000u32,
            "lsr" => 0x2400,
            _ => 0x2800,
        };
        return Ok(word_bytes(
            sf | 0x1ac0_0000 | (rm.idx << 16) | op2 | (rn.idx << 5) | rd.idx,
        ));
    }
    let sh = parse_imm_i128(ops[2])?;
    let bits = if rd.is_64 { 64i128 } else { 32 };
    if !(0..bits).contains(&sh) {
        return Err(asm_err(format!(
            "aarch64 `{mnem}` shift `{sh}` out of range"
        )));
    }
    let sh_u = sh as u32;
    let width_m1 = (bits as u32) - 1;
    let n_bit = u32::from(rd.is_64) << 22;
    let (opc, immr, imms) = match mnem {
        "lsl" => (
            0x5300_0000u32,
            (bits as u32 - sh_u) & width_m1,
            width_m1 - sh_u,
        ),
        "lsr" => (0x5300_0000u32, sh_u, width_m1),
        _ => (0x1300_0000u32, sh_u, width_m1),
    };
    Ok(word_bytes(
        sf | opc | n_bit | (immr << 16) | (imms << 10) | (rn.idx << 5) | rd.idx,
    ))
}

fn encode_mul(ops: &[&str]) -> Result<Vec<u8>, SleighError> {
    require_arity("mul", ops, 3)?;
    let rd = parse_reg_zr(ops[0]).ok_or_else(|| asm_err("invalid aarch64 register"))?;
    let rn = parse_reg_zr(ops[1]).ok_or_else(|| asm_err("invalid aarch64 register"))?;
    let rm = parse_reg_zr(ops[2]).ok_or_else(|| asm_err("invalid aarch64 register"))?;
    if rd.is_64 != rn.is_64 || rd.is_64 != rm.is_64 {
        return Err(asm_err("aarch64 `mul` requires matching widths"));
    }
    let sf = u32::from(rd.is_64) << SF_SHIFT;
    Ok(word_bytes(
        sf | 0x1b00_7c00 | (rm.idx << 16) | (rn.idx << 5) | rd.idx,
    ))
}

fn encode_div(mnem: &str, op2: u32, ops: &[&str]) -> Result<Vec<u8>, SleighError> {
    require_arity(mnem, ops, 3)?;
    let rd = parse_reg_zr(ops[0]).ok_or_else(|| asm_err("invalid aarch64 register"))?;
    let rn = parse_reg_zr(ops[1]).ok_or_else(|| asm_err("invalid aarch64 register"))?;
    let rm = parse_reg_zr(ops[2]).ok_or_else(|| asm_err("invalid aarch64 register"))?;
    if rd.is_64 != rn.is_64 || rd.is_64 != rm.is_64 {
        return Err(asm_err(format!(
            "aarch64 `{mnem}` requires matching widths"
        )));
    }
    let sf = u32::from(rd.is_64) << SF_SHIFT;
    Ok(word_bytes(
        sf | 0x1ac0_0000 | (rm.idx << 16) | op2 | (rn.idx << 5) | rd.idx,
    ))
}

fn encode_ldr_str(
    mnem: &str,
    is_load: bool,
    fixed_size: Option<u32>,
    ops: &[&str],
) -> Result<Vec<u8>, SleighError> {
    if ops.len() < 2 {
        return Err(asm_err(format!("aarch64 `{mnem}` missing operands")));
    }
    let rt = parse_reg_zr(ops[0]).ok_or_else(|| asm_err("invalid aarch64 register"))?;
    let size = match fixed_size {
        Some(s) => {
            if rt.is_64 {
                return Err(asm_err(format!(
                    "aarch64 `{mnem}` requires 32-bit Wt register"
                )));
            }
            s
        }
        None => {
            if rt.is_64 {
                3
            } else {
                2
            }
        }
    };
    let mem = parse_a64_mem(ops, 1)?;
    let opc = if is_load { 1u32 << 22 } else { 0 };
    match mem.mode {
        AddrMode::Unsigned(off) => {
            let scale = 1i128 << size;
            if off < 0 || off % scale != 0 || (off / scale) > i128::from(A64_UIMM12_MAX) {
                return Err(asm_err(format!(
                    "aarch64 `{mnem}` unsigned offset `{off}` out of range/unaligned"
                )));
            }
            let imm12 = (off / scale) as u32;
            Ok(word_bytes(
                (size << 30) | 0x3900_0000 | opc | (imm12 << 10) | (mem.base << 5) | rt.idx,
            ))
        }
        AddrMode::PreIndex(off) => {
            if !(A64_SIMM9_MIN..=A64_SIMM9_MAX).contains(&off) {
                return Err(asm_err(format!(
                    "aarch64 `{mnem}` pre-index `{off}` out of i9 range"
                )));
            }
            let imm9 = (off as i32 as u32) & 0x1ff;
            Ok(word_bytes(
                (size << 30) | 0x3800_0c00 | opc | (imm9 << 12) | (mem.base << 5) | rt.idx,
            ))
        }
        AddrMode::PostIndex(off) => {
            if !(A64_SIMM9_MIN..=A64_SIMM9_MAX).contains(&off) {
                return Err(asm_err(format!(
                    "aarch64 `{mnem}` post-index `{off}` out of i9 range"
                )));
            }
            let imm9 = (off as i32 as u32) & 0x1ff;
            Ok(word_bytes(
                (size << 30) | 0x3800_0400 | opc | (imm9 << 12) | (mem.base << 5) | rt.idx,
            ))
        }
    }
}

fn encode_ldp_stp(mnem: &str, is_load: bool, ops: &[&str]) -> Result<Vec<u8>, SleighError> {
    if ops.len() < 3 {
        return Err(asm_err(format!("aarch64 `{mnem}` missing operands")));
    }
    let rt1 = parse_reg_zr(ops[0]).ok_or_else(|| asm_err("invalid aarch64 register"))?;
    let rt2 = parse_reg_zr(ops[1]).ok_or_else(|| asm_err("invalid aarch64 register"))?;
    if rt1.is_64 != rt2.is_64 {
        return Err(asm_err(format!(
            "aarch64 `{mnem}` requires matching widths"
        )));
    }
    let mem = parse_a64_mem(ops, 2)?;
    let scale: i128 = if rt1.is_64 { 8 } else { 4 };
    let opc = u32::from(rt1.is_64) << SF_SHIFT;
    let l_bit = u32::from(is_load) << 22;
    let (mode_bits, off) = match mem.mode {
        AddrMode::Unsigned(o) => (0x2900_0000u32, o),
        AddrMode::PreIndex(o) => (0x2980_0000u32, o),
        AddrMode::PostIndex(o) => (0x2880_0000u32, o),
    };
    if off % scale != 0 {
        return Err(asm_err(format!(
            "aarch64 `{mnem}` offset `{off}` must be {scale}-byte aligned"
        )));
    }
    let scaled = off / scale;
    if !(A64_SIMM7_MIN..=A64_SIMM7_MAX).contains(&scaled) {
        return Err(asm_err(format!(
            "aarch64 `{mnem}` offset `{off}` out of range"
        )));
    }
    let imm7 = (scaled as i32 as u32) & 0x7f;
    Ok(word_bytes(
        opc | mode_bits | l_bit | (imm7 << 15) | (rt2.idx << 10) | (mem.base << 5) | rt1.idx,
    ))
}

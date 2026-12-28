//! Tier-1 encoders for ARM (A32) and Thumb / Thumb-2 (T32) little-endian instructions.

use crate::error::SleighError;

use super::{
    asm_err, parse_imm_i128, parse_target_u64, parse_u32_imm, require_align, require_arity,
    require_u32_addr, signed_diff,
};

const ARM_ALIGN: u64 = 4;
const THUMB_ALIGN: u64 = 2;
const ARM_PC_BIAS: u64 = 8;
const THUMB_PC_BIAS: u64 = 4;
const ARM_COND_AL: u32 = 0xe;
const ARM_B_RANGE: i128 = 1 << 25;
const ARM_SVC_MAX: u32 = 0x00ff_ffff;
const ARM_IMM12_MAX: i128 = 0xfff;
const THUMB_B16_MIN: i128 = -2048;
const THUMB_B16_MAX: i128 = 2046;
const THUMB_B32_MIN: i128 = -16_777_216;
const THUMB_B32_MAX: i128 = 16_777_214;
const THUMB_BCC16_MIN: i128 = -256;
const THUMB_BCC16_MAX: i128 = 254;
const THUMB_BCC32_MIN: i128 = -1_048_576;
const THUMB_BCC32_MAX: i128 = 1_048_574;
const THUMB_CBZ_MAX: i128 = 126;
const THUMB_LOW_MAX: u32 = 7;
const REG_SP: u32 = 13;
const REG_LR: u32 = 14;
const REG_PC: u32 = 15;
const U8_MAX: u32 = 0xff;
const U16_MAX: u32 = 0xffff;

pub(super) fn parse_arm_reg(name: &str) -> Option<u32> {
    match name.trim().to_ascii_lowercase().as_str() {
        "r0" => Some(0),
        "r1" => Some(1),
        "r2" => Some(2),
        "r3" => Some(3),
        "r4" => Some(4),
        "r5" => Some(5),
        "r6" => Some(6),
        "r7" => Some(7),
        "r8" => Some(8),
        "r9" | "sb" => Some(9),
        "r10" | "sl" => Some(10),
        "r11" | "fp" => Some(11),
        "r12" | "ip" => Some(12),
        "r13" | "sp" => Some(REG_SP),
        "r14" | "lr" => Some(REG_LR),
        "r15" | "pc" => Some(REG_PC),
        _ => None,
    }
}

fn arm_cond_code(cond: &str) -> Option<u32> {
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
        "al" => ARM_COND_AL,
        _ => return None,
    })
}

fn encode_arm_imm12(val: u32) -> Option<u32> {
    for rot in 0..16u32 {
        let rotated = val.rotate_left(rot * 2);
        if rotated <= U8_MAX {
            return Some((rot << 8) | rotated);
        }
    }
    None
}

fn parse_reg_list(raw: &str) -> Result<u16, SleighError> {
    let inner = raw
        .trim()
        .strip_prefix('{')
        .and_then(|s| s.strip_suffix('}'))
        .ok_or_else(|| asm_err(format!("invalid register list `{raw}`")))?;
    let mut mask = 0u16;
    for part in inner.split(',') {
        let p = part.trim();
        if p.is_empty() {
            return Err(asm_err(format!("empty register in list `{raw}`")));
        }
        if let Some((a, b)) = p.split_once('-') {
            let lo = parse_arm_reg(a).ok_or_else(|| asm_err(format!("invalid reg `{a}`")))?;
            let hi = parse_arm_reg(b).ok_or_else(|| asm_err(format!("invalid reg `{b}`")))?;
            if lo > hi {
                return Err(asm_err(format!("reversed register range `{p}`")));
            }
            for r in lo..=hi {
                mask |= 1u16 << r;
            }
        } else {
            let r = parse_arm_reg(p).ok_or_else(|| asm_err(format!("invalid reg `{p}`")))?;
            mask |= 1u16 << r;
        }
    }
    if mask == 0 {
        return Err(asm_err("empty register list"));
    }
    Ok(mask)
}

#[derive(Clone, Copy)]
enum ArmAddrMode {
    Offset(i128),
    PreIndex(i128),
    PostIndex(i128),
}

struct ArmMem {
    base: u32,
    mode: ArmAddrMode,
}

fn parse_arm_mem(ops: &[&str], start: usize) -> Result<ArmMem, SleighError> {
    let rest = ops.get(start..).unwrap_or(&[]);
    if rest.len() == 2 && rest[0].starts_with('[') && rest[0].ends_with(']') {
        let b = parse_arm_reg(&rest[0][1..rest[0].len() - 1])
            .ok_or_else(|| asm_err("invalid base register"))?;
        let off = parse_imm_i128(rest[1])?;
        return Ok(ArmMem {
            base: b,
            mode: ArmAddrMode::PostIndex(off),
        });
    }
    if rest.len() != 1 {
        return Err(asm_err("malformed arm memory operand"));
    }
    let raw = rest[0].trim();
    let (inner, pre) = if let Some(s) = raw.strip_suffix("]!") {
        (s.strip_prefix('['), true)
    } else if let Some(s) = raw.strip_suffix(']') {
        (s.strip_prefix('['), false)
    } else {
        (None, false)
    };
    let inner = inner.ok_or_else(|| asm_err(format!("malformed arm memory operand `{raw}`")))?;
    let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
    if parts.is_empty() || parts.len() > 2 {
        return Err(asm_err(format!("malformed arm memory operand `{raw}`")));
    }
    let base = parse_arm_reg(parts[0]).ok_or_else(|| asm_err("invalid base register"))?;
    let off = if parts.len() == 2 {
        parse_imm_i128(parts[1])?
    } else {
        0
    };
    Ok(ArmMem {
        base,
        mode: if pre {
            ArmAddrMode::PreIndex(off)
        } else {
            ArmAddrMode::Offset(off)
        },
    })
}

fn w32(w: u32) -> Vec<u8> {
    w.to_le_bytes().to_vec()
}

fn w16(h: u16) -> Vec<u8> {
    h.to_le_bytes().to_vec()
}

fn hw_pair(h1: u16, h2: u16) -> Vec<u8> {
    let mut out = Vec::with_capacity(4);
    out.extend_from_slice(&h1.to_le_bytes());
    out.extend_from_slice(&h2.to_le_bytes());
    out
}

/// Encode a single ARM (A32) instruction at `addr`.
pub(super) fn encode_arm(addr: u64, mnem: &str, ops: &[&str]) -> Result<Vec<u8>, SleighError> {
    if mnem.len() == 3
        && let Some(cond) = mnem.strip_prefix('b')
        && let Some(cc) = arm_cond_code(cond)
    {
        return encode_arm_branch(addr, mnem, cc, false, ops);
    }
    match mnem {
        "nop" => {
            require_arity(mnem, ops, 0)?;
            Ok(w32(0xe320_f000))
        }
        "ret" => {
            require_arity(mnem, ops, 0)?;
            Ok(w32(0xe12f_ff1e))
        }
        "trap" => {
            require_arity(mnem, ops, 0)?;
            Ok(w32(0xe120_0070))
        }
        "bkpt" => {
            let imm = if ops.is_empty() {
                0u32
            } else {
                require_arity(mnem, ops, 1)?;
                let v = parse_u32_imm(ops[0], "arm bkpt")?;
                if v > U16_MAX {
                    return Err(asm_err("arm `bkpt` imm out of u16"));
                }
                v
            };
            Ok(w32(0xe120_0070 | ((imm >> 4) << 8) | (imm & 0xf)))
        }
        "svc" | "swi" => {
            let imm = if ops.is_empty() {
                0u32
            } else {
                require_arity(mnem, ops, 1)?;
                let v = parse_u32_imm(ops[0], "arm svc")?;
                if v > ARM_SVC_MAX {
                    return Err(asm_err("arm `svc` imm out of u24"));
                }
                v
            };
            Ok(w32(0xef00_0000 | imm))
        }
        "bx" | "blx" => {
            require_arity(mnem, ops, 1)?;
            let rm = parse_arm_reg(ops[0]).ok_or_else(|| asm_err("invalid arm register"))?;
            if rm == REG_PC {
                return Err(asm_err(format!("arm `{mnem}` requires r0..r14")));
            }
            let base = if mnem == "blx" {
                0xe12f_ff30u32
            } else {
                0xe12f_ff10
            };
            Ok(w32(base | rm))
        }
        "b" | "jmp" | "bl" | "call" => {
            encode_arm_branch(addr, mnem, ARM_COND_AL, matches!(mnem, "bl" | "call"), ops)
        }
        "mov" => encode_arm_mov(ops),
        "movw" => encode_arm_movwt(mnem, 0xe300_0000, ops),
        "movt" => encode_arm_movwt(mnem, 0xe340_0000, ops),
        "mvn" => encode_arm_unary_dp(mnem, 0xf, ops),
        "and" => encode_arm_dp(mnem, 0x0, ops),
        "eor" => encode_arm_dp(mnem, 0x1, ops),
        "sub" => encode_arm_dp(mnem, 0x2, ops),
        "rsb" => encode_arm_dp(mnem, 0x3, ops),
        "add" => encode_arm_dp(mnem, 0x4, ops),
        "orr" => encode_arm_dp(mnem, 0xc, ops),
        "bic" => encode_arm_dp(mnem, 0xe, ops),
        "tst" => encode_arm_cmp(mnem, 0x8, ops),
        "teq" => encode_arm_cmp(mnem, 0x9, ops),
        "cmp" => encode_arm_cmp(mnem, 0xa, ops),
        "cmn" => encode_arm_cmp(mnem, 0xb, ops),
        "lsl" => encode_arm_shift(mnem, 0, ops),
        "lsr" => encode_arm_shift(mnem, 1, ops),
        "asr" => encode_arm_shift(mnem, 2, ops),
        "mul" => {
            require_arity(mnem, ops, 3)?;
            let rd = parse_arm_reg(ops[0]).ok_or_else(|| asm_err("invalid arm register"))?;
            let rn = parse_arm_reg(ops[1]).ok_or_else(|| asm_err("invalid arm register"))?;
            let rm = parse_arm_reg(ops[2]).ok_or_else(|| asm_err("invalid arm register"))?;
            Ok(w32(0xe000_0090 | (rd << 16) | (rm << 8) | rn))
        }
        "ldr" => encode_arm_ldr_str(addr, mnem, true, false, ops),
        "str" => encode_arm_ldr_str(addr, mnem, false, false, ops),
        "ldrb" => encode_arm_ldr_str(addr, mnem, true, true, ops),
        "strb" => encode_arm_ldr_str(addr, mnem, false, true, ops),
        "push" => {
            require_arity(mnem, ops, 1)?;
            let mask = u32::from(parse_reg_list(ops[0])?);
            Ok(w32(0xe92d_0000 | mask))
        }
        "pop" => {
            require_arity(mnem, ops, 1)?;
            let mask = u32::from(parse_reg_list(ops[0])?);
            Ok(w32(0xe8bd_0000 | mask))
        }
        "adr" => encode_arm_adr(addr, ops),
        other => Err(asm_err(format!("unsupported arm instruction `{other}`"))),
    }
}

fn encode_arm_branch(
    addr: u64,
    mnem: &str,
    cc: u32,
    link: bool,
    ops: &[&str],
) -> Result<Vec<u8>, SleighError> {
    require_arity(mnem, ops, 1)?;
    let target = parse_target_u64(ops[0])?;
    let _p = require_u32_addr(addr, "arm pc")?;
    let _t = require_u32_addr(target, "arm branch target")?;
    require_align(addr, ARM_ALIGN, "arm pc")?;
    require_align(target, ARM_ALIGN, "arm branch target")?;
    let diff = signed_diff(target, addr.wrapping_add(ARM_PC_BIAS));
    if !(-ARM_B_RANGE..ARM_B_RANGE).contains(&diff) {
        return Err(asm_err(format!(
            "arm `{mnem}` target {target:#x} out of +/-32 MiB range from {addr:#x}"
        )));
    }
    let l_bit = if link { 1u32 << 24 } else { 0 };
    let imm24 = ((diff >> 2) as u32) & 0x00ff_ffff;
    Ok(w32((cc << 28) | 0x0a00_0000 | l_bit | imm24))
}

fn encode_arm_mov(ops: &[&str]) -> Result<Vec<u8>, SleighError> {
    require_arity("mov", ops, 2)?;
    let rd = parse_arm_reg(ops[0]).ok_or_else(|| asm_err("invalid arm register"))?;
    if let Some(rm) = parse_arm_reg(ops[1]) {
        return Ok(w32(0xe1a0_0000 | (rd << 12) | rm));
    }
    let imm = parse_u32_imm(ops[1], "arm mov")?;
    if imm <= U8_MAX {
        return Ok(w32(0xe3a0_0000 | (rd << 12) | imm));
    }
    let lo = imm & U16_MAX;
    let movw = 0xe300_0000u32 | ((lo >> 12) << 16) | (rd << 12) | (lo & 0xfff);
    let mut out = w32(movw);
    let hi = imm >> 16;
    if hi != 0 {
        let movt = 0xe340_0000u32 | ((hi >> 12) << 16) | (rd << 12) | (hi & 0xfff);
        out.extend_from_slice(&movt.to_le_bytes());
    }
    Ok(out)
}

fn encode_arm_movwt(mnem: &str, base: u32, ops: &[&str]) -> Result<Vec<u8>, SleighError> {
    require_arity(mnem, ops, 2)?;
    let rd = parse_arm_reg(ops[0]).ok_or_else(|| asm_err("invalid arm register"))?;
    let imm = parse_u32_imm(ops[1], mnem)?;
    if imm > U16_MAX {
        return Err(asm_err(format!("arm `{mnem}` imm out of u16")));
    }
    Ok(w32(base | ((imm >> 12) << 16) | (rd << 12) | (imm & 0xfff)))
}

fn encode_arm_unary_dp(mnem: &str, opc: u32, ops: &[&str]) -> Result<Vec<u8>, SleighError> {
    require_arity(mnem, ops, 2)?;
    let rd = parse_arm_reg(ops[0]).ok_or_else(|| asm_err("invalid arm register"))?;
    if let Some(rm) = parse_arm_reg(ops[1]) {
        return Ok(w32((ARM_COND_AL << 28) | (opc << 21) | (rd << 12) | rm));
    }
    let imm = parse_u32_imm(ops[1], mnem)?;
    let enc =
        encode_arm_imm12(imm).ok_or_else(|| asm_err(format!("arm `{mnem}` imm not encodable")))?;
    Ok(w32((ARM_COND_AL << 28)
        | (1 << 25)
        | (opc << 21)
        | (rd << 12)
        | enc))
}

fn encode_arm_dp(mnem: &str, opc: u32, ops: &[&str]) -> Result<Vec<u8>, SleighError> {
    require_arity(mnem, ops, 3)?;
    let rd = parse_arm_reg(ops[0]).ok_or_else(|| asm_err("invalid arm register"))?;
    let rn = parse_arm_reg(ops[1]).ok_or_else(|| asm_err("invalid arm register"))?;
    if let Some(rm) = parse_arm_reg(ops[2]) {
        return Ok(w32((ARM_COND_AL << 28)
            | (opc << 21)
            | (rn << 16)
            | (rd << 12)
            | rm));
    }
    let imm = parse_u32_imm(ops[2], mnem)?;
    let enc =
        encode_arm_imm12(imm).ok_or_else(|| asm_err(format!("arm `{mnem}` imm not encodable")))?;
    Ok(w32((ARM_COND_AL << 28)
        | (1 << 25)
        | (opc << 21)
        | (rn << 16)
        | (rd << 12)
        | enc))
}

fn encode_arm_cmp(mnem: &str, opc: u32, ops: &[&str]) -> Result<Vec<u8>, SleighError> {
    require_arity(mnem, ops, 2)?;
    let rn = parse_arm_reg(ops[0]).ok_or_else(|| asm_err("invalid arm register"))?;
    if let Some(rm) = parse_arm_reg(ops[1]) {
        return Ok(w32((ARM_COND_AL << 28)
            | (opc << 21)
            | (1 << 20)
            | (rn << 16)
            | rm));
    }
    let imm = parse_u32_imm(ops[1], mnem)?;
    let enc =
        encode_arm_imm12(imm).ok_or_else(|| asm_err(format!("arm `{mnem}` imm not encodable")))?;
    Ok(w32((ARM_COND_AL << 28)
        | (1 << 25)
        | (opc << 21)
        | (1 << 20)
        | (rn << 16)
        | enc))
}

fn encode_arm_shift(mnem: &str, stype: u32, ops: &[&str]) -> Result<Vec<u8>, SleighError> {
    require_arity(mnem, ops, 3)?;
    let rd = parse_arm_reg(ops[0]).ok_or_else(|| asm_err("invalid arm register"))?;
    let rm = parse_arm_reg(ops[1]).ok_or_else(|| asm_err("invalid arm register"))?;
    if let Some(rs) = parse_arm_reg(ops[2]) {
        return Ok(w32(0xe1a0_0010
            | (rd << 12)
            | (rs << 8)
            | (stype << 5)
            | rm));
    }
    let sh = parse_imm_i128(ops[2])?;
    if stype == 0 {
        // LSL: imm5 in 0..=31.
        if !(0..=31).contains(&sh) {
            return Err(asm_err(format!("arm `{mnem}` shift `{sh}` out of 0..=31")));
        }
        return Ok(w32(0xe1a0_0000 | (rd << 12) | ((sh as u32) << 7) | rm));
    }
    // LSR/ASR: per ARMv7-A/R, `imm5 == 0` encodes shift-by-32, while `#0` is `MOV rd, rm` (LSL #0).
    if sh == 0 {
        return Ok(w32(0xe1a0_0000 | (rd << 12) | rm));
    }
    if !(1..=32).contains(&sh) {
        return Err(asm_err(format!("arm `{mnem}` shift `{sh}` out of 0..=32")));
    }
    let imm5 = if sh == 32 { 0u32 } else { sh as u32 };
    Ok(w32(0xe1a0_0000
        | (rd << 12)
        | (imm5 << 7)
        | (stype << 5)
        | rm))
}

fn encode_arm_ldr_str(
    addr: u64,
    mnem: &str,
    is_load: bool,
    is_byte: bool,
    ops: &[&str],
) -> Result<Vec<u8>, SleighError> {
    if ops.len() < 2 {
        return Err(asm_err(format!("arm `{mnem}` missing operands")));
    }
    let rt = parse_arm_reg(ops[0]).ok_or_else(|| asm_err("invalid arm register"))?;
    let l_bit = u32::from(is_load) << 20;
    let b_bit = u32::from(is_byte) << 22;
    if is_load && !is_byte && ops.len() == 2 && !ops[1].contains('[') {
        let target = parse_target_u64(ops[1])?;
        let _p = require_u32_addr(addr, "arm pc")?;
        let _t = require_u32_addr(target, "arm ldr target")?;
        let diff = signed_diff(target, addr.wrapping_add(ARM_PC_BIAS));
        let u_bit = u32::from(diff >= 0) << 23;
        let mag = diff.unsigned_abs() as i128;
        if mag > ARM_IMM12_MAX {
            return Err(asm_err("arm PC-relative `ldr` offset out of range"));
        }
        return Ok(w32(0xe510_0000
            | u_bit
            | l_bit
            | (REG_PC << 16)
            | (rt << 12)
            | (mag as u32)));
    }
    let mem = parse_arm_mem(ops, 1)?;
    let (p_bit, w_bit, off) = match mem.mode {
        ArmAddrMode::Offset(o) => (1u32 << 24, 0u32, o),
        ArmAddrMode::PreIndex(o) => (1u32 << 24, 1u32 << 21, o),
        ArmAddrMode::PostIndex(o) => (0u32, 0u32, o),
    };
    let u_bit = u32::from(off >= 0) << 23;
    let mag = off.unsigned_abs() as i128;
    if mag > ARM_IMM12_MAX {
        return Err(asm_err(format!(
            "arm `{mnem}` offset `{off}` out of +/-0xfff"
        )));
    }
    Ok(w32(0xe400_0000
        | p_bit
        | u_bit
        | b_bit
        | w_bit
        | l_bit
        | (mem.base << 16)
        | (rt << 12)
        | (mag as u32)))
}

fn encode_arm_adr(addr: u64, ops: &[&str]) -> Result<Vec<u8>, SleighError> {
    require_arity("adr", ops, 2)?;
    let rd = parse_arm_reg(ops[0]).ok_or_else(|| asm_err("invalid arm register"))?;
    let target = parse_target_u64(ops[1])?;
    let diff = signed_diff(target, addr.wrapping_add(ARM_PC_BIAS));
    let opc = if diff >= 0 { 0x4u32 } else { 0x2 };
    let mag =
        u32::try_from(diff.unsigned_abs()).map_err(|_err| asm_err("arm `adr` out of range"))?;
    let enc = encode_arm_imm12(mag).ok_or_else(|| asm_err("arm `adr` offset not encodable"))?;
    Ok(w32((ARM_COND_AL << 28)
        | (1 << 25)
        | (opc << 21)
        | (REG_PC << 16)
        | (rd << 12)
        | enc))
}

/// Encode a Thumb / Thumb-2 unconditional branch (`link == false`) or `bl` (`link == true`).
pub(super) fn encode_thumb_branch(diff: i128, link: bool) -> Option<Vec<u8>> {
    if (diff & 1) != 0 {
        return None;
    }
    if !link && (THUMB_B16_MIN..=THUMB_B16_MAX).contains(&diff) {
        return Some(w16(0xe000 | (((diff >> 1) as u16) & 0x07ff)));
    }
    if !(THUMB_B32_MIN..=THUMB_B32_MAX).contains(&diff) {
        return None;
    }
    let u = diff as i64 as u32;
    let s = (u >> 24) & 1;
    let i1 = (u >> 23) & 1;
    let i2 = (u >> 22) & 1;
    let j1 = (!(i1 ^ s)) & 1;
    let j2 = (!(i2 ^ s)) & 1;
    let imm10 = (u >> 12) & 0x3ff;
    let imm11 = (u >> 1) & 0x7ff;
    let h1 = (0xf000 | (s << 10) | imm10) as u16;
    let base2 = if link { 0xd000u32 } else { 0x9000 };
    let h2 = (base2 | (j1 << 13) | (j2 << 11) | imm11) as u16;
    Some(hw_pair(h1, h2))
}

fn encode_thumb_mov16(base_h1: u32, rd: u32, imm16: u32) -> [u8; 4] {
    let i = (imm16 >> 11) & 1;
    let imm4 = (imm16 >> 12) & 0xf;
    let imm3 = (imm16 >> 8) & 0x7;
    let imm8 = imm16 & 0xff;
    let b1 = ((base_h1 | (i << 10) | imm4) as u16).to_le_bytes();
    let b2 = (((imm3 << 12) | (rd << 8) | imm8) as u16).to_le_bytes();
    [b1[0], b1[1], b2[0], b2[1]]
}

/// Encode a single Thumb / Thumb-2 (T32) instruction at `addr`.
pub(super) fn encode_thumb(addr: u64, mnem: &str, ops: &[&str]) -> Result<Vec<u8>, SleighError> {
    if mnem.len() == 3
        && let Some(cond) = mnem.strip_prefix('b')
        && let Some(cc) = arm_cond_code(cond)
        && cc < ARM_COND_AL
    {
        return encode_thumb_bcc(addr, mnem, cc, ops);
    }
    match mnem {
        "nop" => {
            require_arity(mnem, ops, 0)?;
            Ok(w16(0xbf00))
        }
        "ret" => {
            require_arity(mnem, ops, 0)?;
            Ok(w16(0x4770))
        }
        "trap" => {
            require_arity(mnem, ops, 0)?;
            Ok(w16(0xbe00))
        }
        "bkpt" => {
            let imm = if ops.is_empty() {
                0u16
            } else {
                require_arity(mnem, ops, 1)?;
                let v = parse_u32_imm(ops[0], "thumb bkpt")?;
                if v > U8_MAX {
                    return Err(asm_err("thumb `bkpt` imm out of u8"));
                }
                v as u16
            };
            Ok(w16(0xbe00 | imm))
        }
        "svc" | "swi" => {
            let imm = if ops.is_empty() {
                0u16
            } else {
                require_arity(mnem, ops, 1)?;
                let v = parse_u32_imm(ops[0], "thumb svc")?;
                if v > U8_MAX {
                    return Err(asm_err("thumb `svc` imm out of u8"));
                }
                v as u16
            };
            Ok(w16(0xdf00 | imm))
        }
        "bx" | "blx" => {
            require_arity(mnem, ops, 1)?;
            let rm = parse_arm_reg(ops[0]).ok_or_else(|| asm_err("invalid thumb register"))?;
            if rm == REG_PC {
                return Err(asm_err(format!("thumb `{mnem}` requires r0..r14")));
            }
            let base = if mnem == "blx" { 0x4780u16 } else { 0x4700 };
            Ok(w16(base | ((rm as u16) << 3)))
        }
        "b" | "jmp" | "bl" | "call" => {
            require_arity(mnem, ops, 1)?;
            let target = parse_target_u64(ops[0])?;
            let _p = require_u32_addr(addr, "thumb pc")?;
            let _t = require_u32_addr(target, "thumb branch target")?;
            require_align(addr, THUMB_ALIGN, "thumb pc")?;
            require_align(target, THUMB_ALIGN, "thumb branch target")?;
            let diff = signed_diff(target, addr.wrapping_add(THUMB_PC_BIAS));
            encode_thumb_branch(diff, matches!(mnem, "bl" | "call")).ok_or_else(|| {
                asm_err(format!(
                    "thumb `{mnem}` target {target:#x} out of range from {addr:#x}"
                ))
            })
        }
        "cbz" | "cbnz" => encode_thumb_cbz(addr, mnem, ops),
        "adr" => encode_thumb_adr(addr, ops),
        "mov" => encode_thumb_mov(false, ops),
        "movs" => encode_thumb_mov(true, ops),
        "add" => encode_thumb_add_sub(false, false, ops),
        "adds" => encode_thumb_add_sub(false, true, ops),
        "sub" => encode_thumb_add_sub(true, false, ops),
        "subs" => encode_thumb_add_sub(true, true, ops),
        "cmp" => encode_thumb_cmp(ops),
        "and" | "ands" => encode_thumb_alu_low(0x0, ops),
        "eor" | "eors" => encode_thumb_alu_low(0x1, ops),
        "tst" => encode_thumb_alu_low(0x8, ops),
        "neg" | "negs" => encode_thumb_alu_low(0x9, ops),
        "rsbs" => encode_thumb_rsbs(ops),
        "orr" | "orrs" => encode_thumb_alu_low(0xc, ops),
        "mvn" | "mvns" => encode_thumb_alu_low(0xf, ops),
        "lsl" | "lsls" => encode_thumb_shift(0x0000, 0x2, false, ops),
        "lsr" | "lsrs" => encode_thumb_shift(0x0800, 0x3, true, ops),
        "asr" | "asrs" => encode_thumb_shift(0x1000, 0x4, true, ops),
        "ldr" => encode_thumb_ldr_str(addr, true, ops),
        "str" => encode_thumb_ldr_str(addr, false, ops),
        "push" => encode_thumb_push_pop(false, ops),
        "pop" => encode_thumb_push_pop(true, ops),
        other => Err(asm_err(format!("unsupported thumb instruction `{other}`"))),
    }
}

fn encode_thumb_bcc(addr: u64, mnem: &str, cc: u32, ops: &[&str]) -> Result<Vec<u8>, SleighError> {
    require_arity(mnem, ops, 1)?;
    let target = parse_target_u64(ops[0])?;
    let _p = require_u32_addr(addr, "thumb pc")?;
    let _t = require_u32_addr(target, "thumb branch target")?;
    require_align(addr, THUMB_ALIGN, "thumb pc")?;
    require_align(target, THUMB_ALIGN, "thumb branch target")?;
    let diff = signed_diff(target, addr.wrapping_add(THUMB_PC_BIAS));
    if (THUMB_BCC16_MIN..=THUMB_BCC16_MAX).contains(&diff) {
        return Ok(w16(0xd000
            | ((cc as u16) << 8)
            | (((diff >> 1) as u16) & 0xff)));
    }
    if !(THUMB_BCC32_MIN..=THUMB_BCC32_MAX).contains(&diff) {
        return Err(asm_err(format!("thumb `{mnem}` target out of range")));
    }
    let u = diff as i64 as u32;
    let s = (u >> 20) & 1;
    let j2 = (u >> 19) & 1;
    let j1 = (u >> 18) & 1;
    let imm6 = (u >> 12) & 0x3f;
    let imm11 = (u >> 1) & 0x7ff;
    let h1 = (0xf000 | (s << 10) | (cc << 6) | imm6) as u16;
    let h2 = (0x8000 | (j1 << 13) | (j2 << 11) | imm11) as u16;
    Ok(hw_pair(h1, h2))
}

fn encode_thumb_cbz(addr: u64, mnem: &str, ops: &[&str]) -> Result<Vec<u8>, SleighError> {
    require_arity(mnem, ops, 2)?;
    let rn = parse_arm_reg(ops[0])
        .filter(|&r| r <= THUMB_LOW_MAX)
        .ok_or_else(|| asm_err(format!("thumb `{mnem}` requires r0..r7")))?;
    let target = parse_target_u64(ops[1])?;
    let _p = require_u32_addr(addr, "thumb pc")?;
    let _t = require_u32_addr(target, "thumb cbz target")?;
    require_align(target, THUMB_ALIGN, "thumb cbz target")?;
    let diff = signed_diff(target, addr.wrapping_add(THUMB_PC_BIAS));
    if !(0..=THUMB_CBZ_MAX).contains(&diff) || (diff & 1) != 0 {
        return Err(asm_err(format!(
            "thumb `{mnem}` offset must be even in 0..=126"
        )));
    }
    let op = if mnem == "cbnz" { 1u16 << 11 } else { 0 };
    let i = ((diff >> 6) & 1) as u16;
    let imm5 = ((diff >> 1) & 0x1f) as u16;
    Ok(w16(0xb100 | op | (i << 9) | (imm5 << 3) | (rn as u16)))
}

fn encode_thumb_adr(addr: u64, ops: &[&str]) -> Result<Vec<u8>, SleighError> {
    require_arity("adr", ops, 2)?;
    let rd = parse_arm_reg(ops[0]).ok_or_else(|| asm_err("invalid thumb register"))?;
    let target = parse_target_u64(ops[1])?;
    let _p = require_u32_addr(addr, "thumb pc")?;
    let _t = require_u32_addr(target, "thumb adr target")?;
    let pc_aligned = addr.wrapping_add(THUMB_PC_BIAS) & !3;
    let diff = signed_diff(target, pc_aligned);
    if rd <= THUMB_LOW_MAX && diff >= 0 && diff % 4 == 0 && (diff / 4) <= i128::from(U8_MAX) {
        return Ok(w16(0xa000 | ((rd as u16) << 8) | ((diff / 4) as u16)));
    }
    let is_sub = diff < 0;
    let mag = diff.unsigned_abs() as i128;
    if mag > ARM_IMM12_MAX {
        return Err(asm_err("thumb `adr` offset out of range"));
    }
    let u = mag as u32;
    let i = (u >> 11) & 1;
    let imm3 = (u >> 8) & 0x7;
    let imm8 = u & 0xff;
    let base = if is_sub { 0xf2af_0000u32 } else { 0xf20f_0000 };
    let h1 = ((base >> 16) | (i << 10)) as u16;
    let h2 = ((imm3 << 12) | (rd << 8) | imm8) as u16;
    Ok(hw_pair(h1, h2))
}

fn encode_thumb_mov(set_flags: bool, ops: &[&str]) -> Result<Vec<u8>, SleighError> {
    require_arity(if set_flags { "movs" } else { "mov" }, ops, 2)?;
    let rd = parse_arm_reg(ops[0]).ok_or_else(|| asm_err("invalid thumb register"))?;
    if let Some(rm) = parse_arm_reg(ops[1]) {
        if set_flags {
            if rd <= THUMB_LOW_MAX && rm <= THUMB_LOW_MAX {
                // `MOVS Rd, Rm` (Encoding T2: LSLS Rd, Rm, #0).
                return Ok(w16(((rm as u16) << 3) | (rd as u16)));
            }
            return Err(asm_err(
                "thumb `movs` reg-reg requires low registers r0..r7",
            ));
        }
        return Ok(w16(0x4600
            | (((rd as u16) & 8) << 4)
            | ((rm as u16) << 3)
            | ((rd as u16) & 7)));
    }
    if rd > 12 {
        return Err(asm_err("thumb `mov` imm supports r0..r12"));
    }
    let imm = parse_u32_imm(ops[1], "thumb mov")?;
    if rd <= THUMB_LOW_MAX && imm <= U8_MAX {
        return Ok(w16(0x2000 | ((rd as u16) << 8) | (imm as u16)));
    }
    if set_flags {
        return Err(asm_err(
            "thumb `movs` immediate requires r0..r7 and imm8 (MOVW/MOVT do not update flags)",
        ));
    }
    let mut out = encode_thumb_mov16(0xf240, rd, imm & U16_MAX).to_vec();
    let hi = imm >> 16;
    if hi != 0 {
        out.extend_from_slice(&encode_thumb_mov16(0xf2c0, rd, hi));
    }
    Ok(out)
}

fn encode_thumb_add_sub(
    is_sub: bool,
    set_flags: bool,
    ops: &[&str],
) -> Result<Vec<u8>, SleighError> {
    let mnem = match (is_sub, set_flags) {
        (false, false) => "add",
        (false, true) => "adds",
        (true, false) => "sub",
        (true, true) => "subs",
    };
    let (rd_s, rn_s, rhs_s) = if ops.len() == 2 {
        (ops[0], ops[0], ops[1])
    } else {
        require_arity(mnem, ops, 3)?;
        (ops[0], ops[1], ops[2])
    };
    let rd = parse_arm_reg(rd_s).ok_or_else(|| asm_err("invalid thumb register"))?;
    let rn = parse_arm_reg(rn_s).ok_or_else(|| asm_err("invalid thumb register"))?;
    if let Some(rm) = parse_arm_reg(rhs_s) {
        if rd <= THUMB_LOW_MAX && rn <= THUMB_LOW_MAX && rm <= THUMB_LOW_MAX {
            let base = if is_sub { 0x1a00u16 } else { 0x1800 };
            return Ok(w16(base
                | ((rm as u16) << 6)
                | ((rn as u16) << 3)
                | (rd as u16)));
        }
        if !is_sub && !set_flags && rd == rn {
            return Ok(w16(0x4400
                | (((rd as u16) & 8) << 4)
                | ((rm as u16) << 3)
                | ((rd as u16) & 7)));
        }
        return Err(asm_err(format!(
            "thumb `{mnem}` cannot encode high registers with flag update"
        )));
    }
    let imm = parse_u32_imm(rhs_s, "thumb alu")?;
    if !set_flags && rd == REG_SP && rn == REG_SP && imm.is_multiple_of(4) && (imm / 4) <= 0x7f {
        let base = if is_sub { 0xb080u16 } else { 0xb000 };
        return Ok(w16(base | ((imm / 4) as u16)));
    }
    if rd == rn && rd <= THUMB_LOW_MAX && imm <= U8_MAX {
        let base = if is_sub { 0x3800u16 } else { 0x3000 };
        return Ok(w16(base | ((rd as u16) << 8) | (imm as u16)));
    }
    if rd <= THUMB_LOW_MAX && rn <= THUMB_LOW_MAX && imm <= 7 {
        let base = if is_sub { 0x1e00u16 } else { 0x1c00 };
        return Ok(w16(base
            | ((imm as u16) << 6)
            | ((rn as u16) << 3)
            | (rd as u16)));
    }
    Err(asm_err(format!("thumb `{mnem}` immediate out of range")))
}

fn encode_thumb_rsbs(ops: &[&str]) -> Result<Vec<u8>, SleighError> {
    require_arity("rsbs", ops, 3)?;
    let rd = parse_arm_reg(ops[0])
        .filter(|&r| r <= THUMB_LOW_MAX)
        .ok_or_else(|| asm_err("thumb `rsbs` requires r0..r7"))?;
    let rn = parse_arm_reg(ops[1])
        .filter(|&r| r <= THUMB_LOW_MAX)
        .ok_or_else(|| asm_err("thumb `rsbs` requires r0..r7"))?;
    let imm = parse_imm_i128(ops[2])?;
    if imm != 0 {
        return Err(asm_err("thumb 16-bit `rsbs` only supports immediate `#0`"));
    }
    Ok(w16(0x4240 | ((rn as u16) << 3) | (rd as u16)))
}

fn encode_thumb_cmp(ops: &[&str]) -> Result<Vec<u8>, SleighError> {
    require_arity("cmp", ops, 2)?;
    let rn = parse_arm_reg(ops[0]).ok_or_else(|| asm_err("invalid thumb register"))?;
    if let Some(rm) = parse_arm_reg(ops[1]) {
        if rn <= THUMB_LOW_MAX && rm <= THUMB_LOW_MAX {
            return Ok(w16(0x4280 | ((rm as u16) << 3) | (rn as u16)));
        }
        return Ok(w16(0x4500
            | (((rn as u16) & 8) << 4)
            | ((rm as u16) << 3)
            | ((rn as u16) & 7)));
    }
    let imm = parse_u32_imm(ops[1], "thumb cmp")?;
    if rn <= THUMB_LOW_MAX && imm <= U8_MAX {
        return Ok(w16(0x2800 | ((rn as u16) << 8) | (imm as u16)));
    }
    Err(asm_err("thumb `cmp` imm out of range"))
}

fn encode_thumb_alu_low(op: u16, ops: &[&str]) -> Result<Vec<u8>, SleighError> {
    let (rd_s, rm_s) = if ops.len() == 2 {
        (ops[0], ops[1])
    } else if ops.len() == 3 && ops[0].eq_ignore_ascii_case(ops[1]) {
        (ops[0], ops[2])
    } else {
        return Err(asm_err("thumb ALU expects 2 low registers (or rd, rd, rm)"));
    };
    let rd = parse_arm_reg(rd_s)
        .filter(|&r| r <= THUMB_LOW_MAX)
        .ok_or_else(|| asm_err("thumb ALU requires r0..r7"))?;
    let rm = parse_arm_reg(rm_s)
        .filter(|&r| r <= THUMB_LOW_MAX)
        .ok_or_else(|| asm_err("thumb ALU requires r0..r7"))?;
    Ok(w16(0x4000 | (op << 6) | ((rm as u16) << 3) | (rd as u16)))
}

fn encode_thumb_shift(
    imm_base: u16,
    reg_op: u16,
    is_right: bool,
    ops: &[&str],
) -> Result<Vec<u8>, SleighError> {
    if ops.len() == 2
        && let (Some(rd), Some(rm)) = (parse_arm_reg(ops[0]), parse_arm_reg(ops[1]))
        && rd <= THUMB_LOW_MAX
        && rm <= THUMB_LOW_MAX
    {
        return Ok(w16(0x4000
            | (reg_op << 6)
            | ((rm as u16) << 3)
            | (rd as u16)));
    }
    require_arity("shift", ops, 3)?;
    let rd = parse_arm_reg(ops[0])
        .filter(|&r| r <= THUMB_LOW_MAX)
        .ok_or_else(|| asm_err("thumb shift requires r0..r7"))?;
    let rm = parse_arm_reg(ops[1])
        .filter(|&r| r <= THUMB_LOW_MAX)
        .ok_or_else(|| asm_err("thumb shift requires r0..r7"))?;
    let sh = parse_imm_i128(ops[2])?;
    if !is_right {
        if !(0..=31).contains(&sh) {
            return Err(asm_err("thumb lsl shift count out of 0..=31"));
        }
        return Ok(w16(imm_base
            | ((sh as u16) << 6)
            | ((rm as u16) << 3)
            | (rd as u16)));
    }
    // Thumb LSRS/ASRS: `imm5 == 0` encodes shift-by-32; `#0` is `MOVS Rd, Rm` (`0x0000`).
    if sh == 0 {
        return Ok(w16(((rm as u16) << 3) | (rd as u16)));
    }
    if !(1..=32).contains(&sh) {
        return Err(asm_err("thumb lsr/asr shift count out of 0..=32"));
    }
    let imm5 = if sh == 32 { 0u16 } else { sh as u16 };
    Ok(w16(imm_base
        | (imm5 << 6)
        | ((rm as u16) << 3)
        | (rd as u16)))
}

fn encode_thumb_ldr_str(addr: u64, is_load: bool, ops: &[&str]) -> Result<Vec<u8>, SleighError> {
    if ops.len() < 2 {
        return Err(asm_err("thumb ldr/str missing operands"));
    }
    let rt = parse_arm_reg(ops[0]).ok_or_else(|| asm_err("invalid thumb register"))?;
    if is_load && ops.len() == 2 && !ops[1].contains('[') {
        let target = parse_target_u64(ops[1])?;
        let _p = require_u32_addr(addr, "thumb pc")?;
        let _t = require_u32_addr(target, "thumb ldr target")?;
        let pc_aligned = addr.wrapping_add(THUMB_PC_BIAS) & !3;
        let diff = signed_diff(target, pc_aligned);
        if rt <= THUMB_LOW_MAX && diff >= 0 && diff % 4 == 0 && (diff / 4) <= i128::from(U8_MAX) {
            return Ok(w16(0x4800 | ((rt as u16) << 8) | ((diff / 4) as u16)));
        }
        let u_bit = if diff >= 0 { 1u16 << 7 } else { 0 };
        let mag = diff.unsigned_abs() as i128;
        if mag > ARM_IMM12_MAX {
            return Err(asm_err("thumb PC-relative `ldr` offset out of range"));
        }
        return Ok(hw_pair(0xf85f | u_bit, ((rt as u16) << 12) | (mag as u16)));
    }
    let mem = parse_arm_mem(ops, 1)?;
    let ArmAddrMode::Offset(off) = mem.mode else {
        return Err(asm_err(
            "thumb ldr/str pre/post-index requires Thumb-2 immediate offset",
        ));
    };
    if !is_load && (mem.base == REG_PC || rt == REG_PC) {
        return Err(asm_err(
            "thumb `str` cannot use `pc` as base or source register",
        ));
    }
    if off >= 0 && off % 4 == 0 {
        let scaled = off / 4;
        if rt <= THUMB_LOW_MAX && mem.base == REG_SP && scaled <= i128::from(U8_MAX) {
            let base = if is_load { 0x9800u16 } else { 0x9000 };
            return Ok(w16(base | ((rt as u16) << 8) | (scaled as u16)));
        }
        if rt <= THUMB_LOW_MAX && mem.base <= THUMB_LOW_MAX && scaled <= 31 {
            let base = if is_load { 0x6800u16 } else { 0x6000 };
            return Ok(w16(base
                | ((scaled as u16) << 6)
                | ((mem.base as u16) << 3)
                | (rt as u16)));
        }
    }
    if (0..=ARM_IMM12_MAX).contains(&off) {
        let base_h1 = if is_load { 0xf8d0u16 } else { 0xf8c0 };
        return Ok(hw_pair(
            base_h1 | (mem.base as u16),
            ((rt as u16) << 12) | (off as u16),
        ));
    }
    Err(asm_err("thumb ldr/str offset out of range"))
}

fn encode_thumb_push_pop(is_pop: bool, ops: &[&str]) -> Result<Vec<u8>, SleighError> {
    let mnem = if is_pop { "pop" } else { "push" };
    require_arity(mnem, ops, 1)?;
    let mask = parse_reg_list(ops[0])?;
    if (mask & (1u16 << REG_SP)) != 0 {
        return Err(asm_err(format!("thumb `{mnem}` cannot include `sp`")));
    }
    if !is_pop && (mask & (1u16 << REG_PC)) != 0 {
        return Err(asm_err("thumb `push` cannot include `pc`"));
    }
    let extra_bit = if is_pop {
        1u16 << REG_PC
    } else {
        1u16 << REG_LR
    };
    if (mask & !(0x00ff | extra_bit)) == 0 {
        let m = if (mask & extra_bit) != 0 {
            1u16 << 8
        } else {
            0
        };
        let base = if is_pop { 0xbc00u16 } else { 0xb400 };
        return Ok(w16(base | m | (mask & 0xff)));
    }
    // ARMv7 Thumb-2 Encoding T2 (`STMDB`/`LDMIA`) is UNPREDICTABLE when BitCount < 2;
    // use Encoding T3 (`STR.W Rt, [sp, #-4]!` / `LDR.W Rt, [sp], #4`) for a single high reg.
    if mask.count_ones() == 1 {
        let rt = mask.trailing_zeros() as u16;
        if is_pop {
            return Ok(hw_pair(0xf85d, (rt << 12) | 0x0b04));
        }
        return Ok(hw_pair(0xf84d, (rt << 12) | 0x0d04));
    }
    if is_pop && (mask & (1u16 << REG_LR)) != 0 && (mask & (1u16 << REG_PC)) != 0 {
        return Err(asm_err("thumb `pop.w` cannot include both `lr` and `pc`"));
    }
    let h1 = if is_pop { 0xe8bdu16 } else { 0xe92d };
    Ok(hw_pair(h1, mask))
}

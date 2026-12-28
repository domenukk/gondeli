//! Tier-1 encoder for RISC-V (`RV32IM` and `RV64IM`) little-endian instructions.

use crate::error::SleighError;

use super::{
    asm_err, parse_imm_i128, parse_imm_u64_bits, parse_target_u64, require_align, require_arity,
    signed_diff,
};

const RV_ALIGN: u64 = 2;
const RV_IMM12_MIN: i128 = -2048;
const RV_IMM12_MAX: i128 = 2047;
const RV_UIMM20_MAX: i128 = 0xf_ffff;
const RV_JAL_RANGE: i128 = 1 << 20;
const RV_BRANCH_RANGE: i128 = 1 << 12;
const RV_REG_ZERO: u32 = 0;
const RV_REG_RA: u32 = 1;
const RV_REG_MAX: u32 = 31;
const RV_OPC_LOAD: u32 = 0x03;
const RV_OPC_OP_IMM: u32 = 0x13;
const RV_OPC_AUIPC: u32 = 0x17;
const RV_OPC_OP_IMM_32: u32 = 0x1b;
const RV_OPC_STORE: u32 = 0x23;
const RV_OPC_OP: u32 = 0x33;
const RV_OPC_LUI: u32 = 0x37;
const RV_OPC_OP_32: u32 = 0x3b;
const RV_OPC_BRANCH: u32 = 0x63;
const RV_OPC_JALR: u32 = 0x67;
const RV_OPC_JAL: u32 = 0x6f;
const RV_F7_M: u32 = 0x01;
const RV_F7_ALT: u32 = 0x20;
const U32_MAX_I128: i128 = 0xffff_ffff;

pub(super) const fn encode_rv_i(imm12: i32, rs1: u32, funct3: u32, rd: u32, opcode: u32) -> u32 {
    (((imm12 as u32) & 0xfff) << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode
}

const fn encode_rv_s(imm12: i32, rs2: u32, rs1: u32, funct3: u32) -> u32 {
    let u = imm12 as u32;
    let hi = (u >> 5) & 0x7f;
    let lo = u & 0x1f;
    (hi << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (lo << 7) | RV_OPC_STORE
}

const fn encode_rv_r(funct7: u32, rs2: u32, rs1: u32, funct3: u32, rd: u32, opcode: u32) -> u32 {
    (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode
}

pub(super) const fn encode_rv_u(imm_hi: u32, rd: u32, opcode: u32) -> u32 {
    (imm_hi & 0xffff_f000) | (rd << 7) | opcode
}

const fn encode_rv_b(imm13: i32, rs2: u32, rs1: u32, funct3: u32) -> u32 {
    let u = imm13 as u32;
    let b12 = (u >> 12) & 1;
    let b11 = (u >> 11) & 1;
    let b10_5 = (u >> 5) & 0x3f;
    let b4_1 = (u >> 1) & 0xf;
    (b12 << 31)
        | (b10_5 << 25)
        | (rs2 << 20)
        | (rs1 << 15)
        | (funct3 << 12)
        | (b4_1 << 8)
        | (b11 << 7)
        | RV_OPC_BRANCH
}

pub(super) const fn encode_rv_j(imm21: i32, rd: u32) -> u32 {
    let u = imm21 as u32;
    let b20 = (u >> 20) & 1;
    let b10_1 = (u >> 1) & 0x3ff;
    let b11 = (u >> 11) & 1;
    let b19_12 = (u >> 12) & 0xff;
    (b20 << 31) | (b10_1 << 21) | (b11 << 20) | (b19_12 << 12) | (rd << 7) | RV_OPC_JAL
}

fn parse_rv_reg(name: &str) -> Option<u32> {
    let lower = name.trim().to_ascii_lowercase();
    if let Some(rest) = lower.strip_prefix('x') {
        let n: u32 = match rest.parse() {
            Ok(v) => v,
            Err(_err) => return None,
        };
        return (n <= RV_REG_MAX).then_some(n);
    }
    match lower.as_str() {
        "zero" => Some(0),
        "ra" => Some(1),
        "sp" => Some(2),
        "gp" => Some(3),
        "tp" => Some(4),
        "t0" => Some(5),
        "t1" => Some(6),
        "t2" => Some(7),
        "s0" | "fp" => Some(8),
        "s1" => Some(9),
        "a0" => Some(10),
        "a1" => Some(11),
        "a2" => Some(12),
        "a3" => Some(13),
        "a4" => Some(14),
        "a5" => Some(15),
        "a6" => Some(16),
        "a7" => Some(17),
        "s2" => Some(18),
        "s3" => Some(19),
        "s4" => Some(20),
        "s5" => Some(21),
        "s6" => Some(22),
        "s7" => Some(23),
        "s8" => Some(24),
        "s9" => Some(25),
        "s10" => Some(26),
        "s11" => Some(27),
        "t3" => Some(28),
        "t4" => Some(29),
        "t5" => Some(30),
        "t6" => Some(31),
        _ => None,
    }
}

struct RvMem {
    imm: i32,
    base: u32,
}

fn parse_rv_mem(raw: &str, mnem: &str) -> Result<RvMem, SleighError> {
    let trimmed = raw.trim();
    let Some(open) = trimmed.find('(') else {
        return Err(asm_err(format!(
            "riscv `{mnem}` expected `imm(reg)`, got `{raw}`"
        )));
    };
    let Some(close) = trimmed.rfind(')') else {
        return Err(asm_err(format!(
            "riscv `{mnem}` expected `imm(reg)`, got `{raw}`"
        )));
    };
    if close + 1 != trimmed.len() {
        return Err(asm_err(format!(
            "riscv `{mnem}` malformed memory operand `{raw}`"
        )));
    }
    let disp_str = trimmed[..open].trim();
    let imm = if disp_str.is_empty() {
        0i32
    } else {
        let v = parse_imm_i128(disp_str)?;
        if !(RV_IMM12_MIN..=RV_IMM12_MAX).contains(&v) {
            return Err(asm_err(format!(
                "riscv `{mnem}` offset `{disp_str}` out of signed 12-bit range"
            )));
        }
        v as i32
    };
    let base_str = trimmed[open + 1..close].trim();
    let base = parse_rv_reg(base_str)
        .ok_or_else(|| asm_err(format!("invalid riscv register `{base_str}`")))?;
    Ok(RvMem { imm, base })
}

fn label(is_64: bool) -> &'static str {
    if is_64 { "riscv64" } else { "riscv32" }
}

fn req_reg(raw: &str, is_64: bool) -> Result<u32, SleighError> {
    parse_rv_reg(raw).ok_or_else(|| asm_err(format!("invalid {} register `{raw}`", label(is_64))))
}

fn w32(w: u32) -> Vec<u8> {
    w.to_le_bytes().to_vec()
}

fn encode_rv64_li(rd: u32, imm: i64, out: &mut Vec<u8>) {
    if (RV_IMM12_MIN..=RV_IMM12_MAX).contains(&i128::from(imm)) {
        out.extend_from_slice(
            &encode_rv_i(imm as i32, RV_REG_ZERO, 0, rd, RV_OPC_OP_IMM).to_le_bytes(),
        );
        return;
    }
    if (-0x8000_0800..=0x7fff_f7ff).contains(&imm) {
        let lo = (imm << 52) >> 52;
        let hi = (imm - lo) as i32;
        out.extend_from_slice(&encode_rv_u(hi as u32, rd, RV_OPC_LUI).to_le_bytes());
        if lo != 0 {
            out.extend_from_slice(&encode_rv_i(lo as i32, rd, 0, rd, RV_OPC_OP_IMM).to_le_bytes());
        }
        return;
    }
    let lo = (imm << 52) >> 52;
    let hi = imm.wrapping_sub(lo) >> 12;
    encode_rv64_li(rd, hi, out);
    out.extend_from_slice(&encode_rv_i(12, rd, 1, rd, RV_OPC_OP_IMM).to_le_bytes());
    if lo != 0 {
        out.extend_from_slice(&encode_rv_i(lo as i32, rd, 0, rd, RV_OPC_OP_IMM).to_le_bytes());
    }
}

fn encode_rv32_li(rd: u32, raw_str: &str) -> Result<Vec<u8>, SleighError> {
    let raw = parse_imm_i128(raw_str)?;
    let imm32 = if (i128::from(i32::MIN)..=i128::from(i32::MAX)).contains(&raw) {
        raw as i32
    } else if (0..=U32_MAX_I128).contains(&raw) {
        (raw as u32) as i32
    } else {
        return Err(asm_err(format!(
            "riscv32 `li` immediate `{raw_str}` exceeds 32 bits"
        )));
    };
    if (RV_IMM12_MIN..=RV_IMM12_MAX).contains(&i128::from(imm32)) {
        return Ok(w32(encode_rv_i(imm32, RV_REG_ZERO, 0, rd, RV_OPC_OP_IMM)));
    }
    let lo = (imm32 << 20) >> 20;
    let hi = imm32.wrapping_sub(lo) as u32;
    let mut out = w32(encode_rv_u(hi, rd, RV_OPC_LUI));
    if lo != 0 {
        out.extend_from_slice(&encode_rv_i(lo, rd, 0, rd, RV_OPC_OP_IMM).to_le_bytes());
    }
    Ok(out)
}

/// Encode a single RISC-V (`RV32` when `!is_64`, `RV64` when `is_64`) instruction at `addr`.
pub(super) fn encode_riscv(
    addr: u64,
    mnem: &str,
    ops: &[&str],
    is_64: bool,
) -> Result<Vec<u8>, SleighError> {
    match mnem {
        "nop" => {
            require_arity(mnem, ops, 0)?;
            Ok(w32(encode_rv_i(0, 0, 0, 0, RV_OPC_OP_IMM)))
        }
        "ret" => {
            require_arity(mnem, ops, 0)?;
            Ok(w32(encode_rv_i(0, RV_REG_RA, 0, RV_REG_ZERO, RV_OPC_JALR)))
        }
        "ecall" => {
            require_arity(mnem, ops, 0)?;
            Ok(w32(0x0000_0073))
        }
        "trap" | "ebreak" => {
            require_arity(mnem, ops, 0)?;
            Ok(w32(0x0010_0073))
        }
        "j" | "jmp" | "call" => {
            require_arity(mnem, ops, 1)?;
            let rd = if mnem == "call" {
                RV_REG_RA
            } else {
                RV_REG_ZERO
            };
            encode_jal(addr, mnem, rd, ops[0], is_64)
        }
        "jal" => {
            if ops.len() == 1 {
                encode_jal(addr, mnem, RV_REG_RA, ops[0], is_64)
            } else {
                require_arity(mnem, ops, 2)?;
                let rd = req_reg(ops[0], is_64)?;
                encode_jal(addr, mnem, rd, ops[1], is_64)
            }
        }
        "jr" => {
            require_arity(mnem, ops, 1)?;
            let rs = req_reg(ops[0], is_64)?;
            Ok(w32(encode_rv_i(0, rs, 0, RV_REG_ZERO, RV_OPC_JALR)))
        }
        "jalr" => encode_jalr(ops, is_64),
        "lui" => encode_u_type(mnem, RV_OPC_LUI, ops, is_64),
        "auipc" => encode_u_type(mnem, RV_OPC_AUIPC, ops, is_64),
        "mv" => {
            require_arity(mnem, ops, 2)?;
            Ok(w32(encode_rv_i(
                0,
                req_reg(ops[1], is_64)?,
                0,
                req_reg(ops[0], is_64)?,
                RV_OPC_OP_IMM,
            )))
        }
        "not" => {
            require_arity(mnem, ops, 2)?;
            Ok(w32(encode_rv_i(
                -1,
                req_reg(ops[1], is_64)?,
                4,
                req_reg(ops[0], is_64)?,
                RV_OPC_OP_IMM,
            )))
        }
        "neg" => {
            require_arity(mnem, ops, 2)?;
            Ok(w32(encode_rv_r(
                RV_F7_ALT,
                req_reg(ops[1], is_64)?,
                RV_REG_ZERO,
                0,
                req_reg(ops[0], is_64)?,
                RV_OPC_OP,
            )))
        }
        "mov" | "li" => {
            require_arity(mnem, ops, 2)?;
            let rd = req_reg(ops[0], is_64)?;
            if mnem == "mov"
                && let Some(rs) = parse_rv_reg(ops[1])
            {
                return Ok(w32(encode_rv_i(0, rs, 0, rd, RV_OPC_OP_IMM)));
            }
            if is_64 {
                let imm = parse_imm_u64_bits(ops[1])? as i64;
                let mut out = Vec::with_capacity(8);
                encode_rv64_li(rd, imm, &mut out);
                Ok(out)
            } else {
                encode_rv32_li(rd, ops[1])
            }
        }
        "lb" => encode_load(mnem, 0, ops, is_64),
        "lh" => encode_load(mnem, 1, ops, is_64),
        "lw" => encode_load(mnem, 2, ops, is_64),
        "ld" => {
            req_64(mnem, is_64)?;
            encode_load(mnem, 3, ops, is_64)
        }
        "lbu" => encode_load(mnem, 4, ops, is_64),
        "lhu" => encode_load(mnem, 5, ops, is_64),
        "lwu" => {
            req_64(mnem, is_64)?;
            encode_load(mnem, 6, ops, is_64)
        }
        "sb" => encode_store(mnem, 0, ops, is_64),
        "sh" => encode_store(mnem, 1, ops, is_64),
        "sw" => encode_store(mnem, 2, ops, is_64),
        "sd" => {
            req_64(mnem, is_64)?;
            encode_store(mnem, 3, ops, is_64)
        }
        "addi" => encode_alu_i(mnem, 0, RV_OPC_OP_IMM, ops, is_64),
        "slti" => encode_alu_i(mnem, 2, RV_OPC_OP_IMM, ops, is_64),
        "sltiu" => encode_alu_i(mnem, 3, RV_OPC_OP_IMM, ops, is_64),
        "xori" => encode_alu_i(mnem, 4, RV_OPC_OP_IMM, ops, is_64),
        "ori" => encode_alu_i(mnem, 6, RV_OPC_OP_IMM, ops, is_64),
        "andi" => encode_alu_i(mnem, 7, RV_OPC_OP_IMM, ops, is_64),
        "addiw" => {
            req_64(mnem, is_64)?;
            encode_alu_i(mnem, 0, RV_OPC_OP_IMM_32, ops, is_64)
        }
        "slli" => encode_shift_i(
            mnem,
            1,
            0,
            RV_OPC_OP_IMM,
            if is_64 { 63 } else { 31 },
            ops,
            is_64,
        ),
        "srli" => encode_shift_i(
            mnem,
            5,
            0,
            RV_OPC_OP_IMM,
            if is_64 { 63 } else { 31 },
            ops,
            is_64,
        ),
        "srai" => encode_shift_i(
            mnem,
            5,
            RV_F7_ALT << 5,
            RV_OPC_OP_IMM,
            if is_64 { 63 } else { 31 },
            ops,
            is_64,
        ),
        "slliw" => {
            req_64(mnem, is_64)?;
            encode_shift_i(mnem, 1, 0, RV_OPC_OP_IMM_32, 31, ops, is_64)
        }
        "srliw" => {
            req_64(mnem, is_64)?;
            encode_shift_i(mnem, 5, 0, RV_OPC_OP_IMM_32, 31, ops, is_64)
        }
        "sraiw" => {
            req_64(mnem, is_64)?;
            encode_shift_i(mnem, 5, RV_F7_ALT << 5, RV_OPC_OP_IMM_32, 31, ops, is_64)
        }
        "add" => encode_alu_r(mnem, 0, 0, RV_OPC_OP, ops, is_64),
        "sub" => encode_alu_r(mnem, RV_F7_ALT, 0, RV_OPC_OP, ops, is_64),
        "sll" => encode_alu_r(mnem, 0, 1, RV_OPC_OP, ops, is_64),
        "slt" => encode_alu_r(mnem, 0, 2, RV_OPC_OP, ops, is_64),
        "sltu" => encode_alu_r(mnem, 0, 3, RV_OPC_OP, ops, is_64),
        "xor" => encode_alu_r(mnem, 0, 4, RV_OPC_OP, ops, is_64),
        "srl" => encode_alu_r(mnem, 0, 5, RV_OPC_OP, ops, is_64),
        "sra" => encode_alu_r(mnem, RV_F7_ALT, 5, RV_OPC_OP, ops, is_64),
        "or" => encode_alu_r(mnem, 0, 6, RV_OPC_OP, ops, is_64),
        "and" => encode_alu_r(mnem, 0, 7, RV_OPC_OP, ops, is_64),
        "mul" => encode_alu_r(mnem, RV_F7_M, 0, RV_OPC_OP, ops, is_64),
        "mulh" => encode_alu_r(mnem, RV_F7_M, 1, RV_OPC_OP, ops, is_64),
        "mulhsu" => encode_alu_r(mnem, RV_F7_M, 2, RV_OPC_OP, ops, is_64),
        "mulhu" => encode_alu_r(mnem, RV_F7_M, 3, RV_OPC_OP, ops, is_64),
        "div" => encode_alu_r(mnem, RV_F7_M, 4, RV_OPC_OP, ops, is_64),
        "divu" => encode_alu_r(mnem, RV_F7_M, 5, RV_OPC_OP, ops, is_64),
        "rem" => encode_alu_r(mnem, RV_F7_M, 6, RV_OPC_OP, ops, is_64),
        "remu" => encode_alu_r(mnem, RV_F7_M, 7, RV_OPC_OP, ops, is_64),
        "addw" => {
            req_64(mnem, is_64)?;
            encode_alu_r(mnem, 0, 0, RV_OPC_OP_32, ops, is_64)
        }
        "subw" => {
            req_64(mnem, is_64)?;
            encode_alu_r(mnem, RV_F7_ALT, 0, RV_OPC_OP_32, ops, is_64)
        }
        "sllw" => {
            req_64(mnem, is_64)?;
            encode_alu_r(mnem, 0, 1, RV_OPC_OP_32, ops, is_64)
        }
        "srlw" => {
            req_64(mnem, is_64)?;
            encode_alu_r(mnem, 0, 5, RV_OPC_OP_32, ops, is_64)
        }
        "sraw" => {
            req_64(mnem, is_64)?;
            encode_alu_r(mnem, RV_F7_ALT, 5, RV_OPC_OP_32, ops, is_64)
        }
        "mulw" => {
            req_64(mnem, is_64)?;
            encode_alu_r(mnem, RV_F7_M, 0, RV_OPC_OP_32, ops, is_64)
        }
        "divw" => {
            req_64(mnem, is_64)?;
            encode_alu_r(mnem, RV_F7_M, 4, RV_OPC_OP_32, ops, is_64)
        }
        "divuw" => {
            req_64(mnem, is_64)?;
            encode_alu_r(mnem, RV_F7_M, 5, RV_OPC_OP_32, ops, is_64)
        }
        "remw" => {
            req_64(mnem, is_64)?;
            encode_alu_r(mnem, RV_F7_M, 6, RV_OPC_OP_32, ops, is_64)
        }
        "remuw" => {
            req_64(mnem, is_64)?;
            encode_alu_r(mnem, RV_F7_M, 7, RV_OPC_OP_32, ops, is_64)
        }
        "beq" => encode_branch(addr, mnem, 0, ops, false, is_64),
        "bne" => encode_branch(addr, mnem, 1, ops, false, is_64),
        "blt" => encode_branch(addr, mnem, 4, ops, false, is_64),
        "bge" => encode_branch(addr, mnem, 5, ops, false, is_64),
        "bltu" => encode_branch(addr, mnem, 6, ops, false, is_64),
        "bgeu" => encode_branch(addr, mnem, 7, ops, false, is_64),
        "bgt" => encode_branch(addr, mnem, 4, ops, true, is_64),
        "ble" => encode_branch(addr, mnem, 5, ops, true, is_64),
        "bgtu" => encode_branch(addr, mnem, 6, ops, true, is_64),
        "bleu" => encode_branch(addr, mnem, 7, ops, true, is_64),
        "beqz" => {
            require_arity(mnem, ops, 2)?;
            encode_branch(addr, mnem, 0, &[ops[0], "zero", ops[1]], false, is_64)
        }
        "bnez" => {
            require_arity(mnem, ops, 2)?;
            encode_branch(addr, mnem, 1, &[ops[0], "zero", ops[1]], false, is_64)
        }
        "bltz" => {
            require_arity(mnem, ops, 2)?;
            encode_branch(addr, mnem, 4, &[ops[0], "zero", ops[1]], false, is_64)
        }
        "bgez" => {
            require_arity(mnem, ops, 2)?;
            encode_branch(addr, mnem, 5, &[ops[0], "zero", ops[1]], false, is_64)
        }
        "blez" => {
            require_arity(mnem, ops, 2)?;
            encode_branch(addr, mnem, 5, &["zero", ops[0], ops[1]], false, is_64)
        }
        "bgtz" => {
            require_arity(mnem, ops, 2)?;
            encode_branch(addr, mnem, 4, &["zero", ops[0], ops[1]], false, is_64)
        }
        other => Err(asm_err(format!(
            "unsupported {} instruction `{other}`",
            label(is_64)
        ))),
    }
}

fn req_64(mnem: &str, is_64: bool) -> Result<(), SleighError> {
    if !is_64 {
        return Err(asm_err(format!("riscv `{mnem}` requires riscv64")));
    }
    Ok(())
}

fn encode_jal(
    addr: u64,
    mnem: &str,
    rd: u32,
    raw_target: &str,
    is_64: bool,
) -> Result<Vec<u8>, SleighError> {
    let target = parse_target_u64(raw_target)?;
    if !is_64 {
        let _p = super::require_u32_addr(addr, "riscv32 pc")?;
        let _t = super::require_u32_addr(target, "riscv32 jump target")?;
    }
    require_align(addr, RV_ALIGN, "riscv pc")?;
    require_align(target, RV_ALIGN, "riscv jump target")?;
    let diff = signed_diff(target, addr);
    if !(-RV_JAL_RANGE..RV_JAL_RANGE).contains(&diff) {
        return Err(asm_err(format!(
            "{} `{mnem}` target {target:#x} out of +/-1 MiB range from {addr:#x}",
            label(is_64)
        )));
    }
    Ok(w32(encode_rv_j(diff as i32, rd)))
}

fn encode_jalr(ops: &[&str], is_64: bool) -> Result<Vec<u8>, SleighError> {
    match ops.len() {
        1 => Ok(w32(encode_rv_i(
            0,
            req_reg(ops[0], is_64)?,
            0,
            RV_REG_RA,
            RV_OPC_JALR,
        ))),
        2 => {
            let rd = req_reg(ops[0], is_64)?;
            let mem = parse_rv_mem(ops[1], "jalr")?;
            Ok(w32(encode_rv_i(mem.imm, mem.base, 0, rd, RV_OPC_JALR)))
        }
        3 => {
            let rd = req_reg(ops[0], is_64)?;
            let rs1 = req_reg(ops[1], is_64)?;
            let imm = parse_imm_i128(ops[2])?;
            if !(RV_IMM12_MIN..=RV_IMM12_MAX).contains(&imm) {
                return Err(asm_err("riscv `jalr` immediate out of signed 12-bit range"));
            }
            Ok(w32(encode_rv_i(imm as i32, rs1, 0, rd, RV_OPC_JALR)))
        }
        _ => Err(asm_err("riscv `jalr` expects 1, 2, or 3 operands")),
    }
}

fn encode_u_type(
    mnem: &str,
    opcode: u32,
    ops: &[&str],
    is_64: bool,
) -> Result<Vec<u8>, SleighError> {
    require_arity(mnem, ops, 2)?;
    let rd = req_reg(ops[0], is_64)?;
    let imm = parse_imm_i128(ops[1])?;
    if !(0..=RV_UIMM20_MAX).contains(&imm) {
        return Err(asm_err(format!(
            "riscv `{mnem}` immediate `{}` out of 0..=0xfffff",
            ops[1]
        )));
    }
    Ok(w32(encode_rv_u((imm as u32) << 12, rd, opcode)))
}

fn encode_load(mnem: &str, f3: u32, ops: &[&str], is_64: bool) -> Result<Vec<u8>, SleighError> {
    require_arity(mnem, ops, 2)?;
    let rd = req_reg(ops[0], is_64)?;
    let mem = parse_rv_mem(ops[1], mnem)?;
    Ok(w32(encode_rv_i(mem.imm, mem.base, f3, rd, RV_OPC_LOAD)))
}

fn encode_store(mnem: &str, f3: u32, ops: &[&str], is_64: bool) -> Result<Vec<u8>, SleighError> {
    require_arity(mnem, ops, 2)?;
    let rs2 = req_reg(ops[0], is_64)?;
    let mem = parse_rv_mem(ops[1], mnem)?;
    Ok(w32(encode_rv_s(mem.imm, rs2, mem.base, f3)))
}

fn encode_alu_i(
    mnem: &str,
    f3: u32,
    opcode: u32,
    ops: &[&str],
    is_64: bool,
) -> Result<Vec<u8>, SleighError> {
    require_arity(mnem, ops, 3)?;
    let rd = req_reg(ops[0], is_64)?;
    let rs1 = req_reg(ops[1], is_64)?;
    let imm = parse_imm_i128(ops[2])?;
    if !(RV_IMM12_MIN..=RV_IMM12_MAX).contains(&imm) {
        return Err(asm_err(format!(
            "{} `{mnem}` immediate `{}` out of signed 12-bit range",
            label(is_64),
            ops[2]
        )));
    }
    Ok(w32(encode_rv_i(imm as i32, rs1, f3, rd, opcode)))
}

fn encode_shift_i(
    mnem: &str,
    f3: u32,
    hi_bits: u32,
    opcode: u32,
    max_shamt: i128,
    ops: &[&str],
    is_64: bool,
) -> Result<Vec<u8>, SleighError> {
    require_arity(mnem, ops, 3)?;
    let rd = req_reg(ops[0], is_64)?;
    let rs1 = req_reg(ops[1], is_64)?;
    let sh = parse_imm_i128(ops[2])?;
    if !(0..=max_shamt).contains(&sh) {
        return Err(asm_err(format!(
            "{} `{mnem}` shift `{sh}` out of 0..={max_shamt}",
            label(is_64)
        )));
    }
    Ok(w32(encode_rv_i(
        (hi_bits | (sh as u32)) as i32,
        rs1,
        f3,
        rd,
        opcode,
    )))
}

fn encode_alu_r(
    mnem: &str,
    f7: u32,
    f3: u32,
    opcode: u32,
    ops: &[&str],
    is_64: bool,
) -> Result<Vec<u8>, SleighError> {
    require_arity(mnem, ops, 3)?;
    let rd = req_reg(ops[0], is_64)?;
    let rs1 = req_reg(ops[1], is_64)?;
    let rs2 = req_reg(ops[2], is_64)?;
    Ok(w32(encode_rv_r(f7, rs2, rs1, f3, rd, opcode)))
}

fn encode_branch(
    addr: u64,
    mnem: &str,
    f3: u32,
    ops: &[&str],
    swap: bool,
    is_64: bool,
) -> Result<Vec<u8>, SleighError> {
    require_arity(mnem, ops, 3)?;
    let r1 = req_reg(ops[0], is_64)?;
    let r2 = req_reg(ops[1], is_64)?;
    let (rs1, rs2) = if swap { (r2, r1) } else { (r1, r2) };
    let target = parse_target_u64(ops[2])?;
    if !is_64 {
        let _p = super::require_u32_addr(addr, "riscv32 pc")?;
        let _t = super::require_u32_addr(target, "riscv32 branch target")?;
    }
    require_align(addr, RV_ALIGN, "riscv pc")?;
    require_align(target, RV_ALIGN, "riscv branch target")?;
    let diff = signed_diff(target, addr);
    if !(-RV_BRANCH_RANGE..RV_BRANCH_RANGE).contains(&diff) {
        return Err(asm_err(format!(
            "{} `{mnem}` target {target:#x} out of +/-4 KiB range from {addr:#x}",
            label(is_64)
        )));
    }
    Ok(w32(encode_rv_b(diff as i32, rs2, rs1, f3)))
}

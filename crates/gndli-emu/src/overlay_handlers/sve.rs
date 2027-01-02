// SPDX-License-Identifier: MIT OR Apache-2.0
//! Architectural AArch64 SVE, SVE2, and SME `CALLOTHER` execution handler (`aarch64_sve_exec`).
//!
//! Stores configurable vector length `VL` (default 256-bit / 32 bytes, `128..=2048` bits in
//! 128-bit increments), streaming `SVL`, `Z0..Z31` (synchronizing lower 128/256 bits with
//! `q0..q31`/`z0..z31`), `P0..P15`, `FFR`, `SVCR.{SM,ZA}`, and SME 2D tile `ZA` (`SVL x SVL`)
//! inside `CpuState::reg_file` extra space for full snapshot, TTD, and `wasm32` parity.

use gndli_core::{Address, AddressSpaceId};
use gndli_sleigh::{ExecutionFidelity, IsaInfo, UserOpId};
use rustc_apfloat::ieee::{Double, Single};
use rustc_apfloat::{Float, Round};

use crate::error::EmuExit;
use crate::overlay_handlers::{UserOpContext, UserOpOutcome};
use crate::state::{CpuState, RoundingMode};
use crate::value::Value;

const SVE_OP_NAME: &str = "aarch64_sve_exec";

/// Default SVE vector length in bytes (`256` bits = `32` bytes).
pub const DEFAULT_SVE_VL_BYTES: usize = 32;
/// Minimum SVE vector length in bytes (`128` bits = `16` bytes).
pub const MIN_SVE_VL_BYTES: usize = 16;
/// Maximum SVE vector length in bytes (`2048` bits = `256` bytes).
pub const MAX_SVE_VL_BYTES: usize = 256;
/// Maximum predicate register width in bytes (`2048 / 8 = 32` bytes).
pub const MAX_SVE_PL_BYTES: usize = MAX_SVE_VL_BYTES / 8;

/// Private snapshotable storage space inside `CpuState::reg_file` for SVE/SVE2/SME state.
const SVE_STATE_SPACE: AddressSpaceId = AddressSpaceId(0xff52);
const OFF_VL_BYTES: u64 = 0;
const OFF_SVL_BYTES: u64 = 4;
const OFF_SVCR: u64 = 8;
const OFF_Z: u64 = 16;
const OFF_LAST_Z32: u64 = OFF_Z + 32 * (MAX_SVE_VL_BYTES as u64);
const OFF_P: u64 = OFF_LAST_Z32 + 32 * 32;
const OFF_FFR: u64 = OFF_P + 16 * (MAX_SVE_PL_BYTES as u64);
const OFF_ZA: u64 = OFF_FFR + (MAX_SVE_PL_BYTES as u64);

const SVCR_SM_BIT: u64 = 1 << 0;
const SVCR_ZA_BIT: u64 = 1 << 1;

const X_NAMES: [&str; 31] = [
    "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13", "x14",
    "x15", "x16", "x17", "x18", "x19", "x20", "x21", "x22", "x23", "x24", "x25", "x26", "x27",
    "x28", "x29", "x30",
];
const Q_NAMES: [&str; 32] = [
    "q0", "q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "q9", "q10", "q11", "q12", "q13", "q14",
    "q15", "q16", "q17", "q18", "q19", "q20", "q21", "q22", "q23", "q24", "q25", "q26", "q27",
    "q28", "q29", "q30", "q31",
];
const Z_NAMES: [&str; 32] = [
    "z0", "z1", "z2", "z3", "z4", "z5", "z6", "z7", "z8", "z9", "z10", "z11", "z12", "z13", "z14",
    "z15", "z16", "z17", "z18", "z19", "z20", "z21", "z22", "z23", "z24", "z25", "z26", "z27",
    "z28", "z29", "z30", "z31",
];
const P_NAMES: [&str; 16] = [
    "p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8", "p9", "p10", "p11", "p12", "p13", "p14",
    "p15",
];

fn read_u32_state(cpu: &CpuState, off: u64) -> u32 {
    let mut b = [0u8; 4];
    cpu.reg_file.read_raw(SVE_STATE_SPACE, off, &mut b);
    u32::from_le_bytes(b)
}

fn write_u32_state(cpu: &mut CpuState, off: u64, val: u32) {
    cpu.reg_file
        .write_raw(SVE_STATE_SPACE, off, &val.to_le_bytes());
}

fn read_u64_state(cpu: &CpuState, off: u64) -> u64 {
    let mut b = [0u8; 8];
    cpu.reg_file.read_raw(SVE_STATE_SPACE, off, &mut b);
    u64::from_le_bytes(b)
}

fn write_u64_state(cpu: &mut CpuState, off: u64, val: u64) {
    cpu.reg_file
        .write_raw(SVE_STATE_SPACE, off, &val.to_le_bytes());
}

/// Return configured non-streaming SVE vector length in bytes (default `32` = 256-bit).
#[must_use]
pub fn vl_bytes(cpu: &CpuState) -> usize {
    let raw = read_u32_state(cpu, OFF_VL_BYTES) as usize;
    if raw == 0 {
        DEFAULT_SVE_VL_BYTES
    } else {
        raw.clamp(MIN_SVE_VL_BYTES, MAX_SVE_VL_BYTES) & !15
    }
}

/// Configure non-streaming SVE vector length in bits (`128..=2048`, multiple of 128).
// PUBLIC-SDK: Configurable SVE VL (128..=2048 bits) API for embedders and tests.
pub fn set_vl_bits(cpu: &mut CpuState, bits: usize) -> Result<(), String> {
    if !(128..=2048).contains(&bits) || !bits.is_multiple_of(128) {
        return Err(format!(
            "invalid SVE VL {bits} bits (must be 128..=2048 in 128-bit increments)"
        ));
    }
    write_u32_state(cpu, OFF_VL_BYTES, (bits / 8) as u32);
    Ok(())
}

/// Return configured SME streaming vector length `SVL` in bytes (default `32` = 256-bit).
#[must_use]
pub fn svl_bytes(cpu: &CpuState) -> usize {
    let raw = read_u32_state(cpu, OFF_SVL_BYTES) as usize;
    if raw == 0 {
        DEFAULT_SVE_VL_BYTES
    } else {
        raw.clamp(MIN_SVE_VL_BYTES, MAX_SVE_VL_BYTES) & !15
    }
}

/// Configure SME streaming vector length `SVL` in bits (`128..=2048`, multiple of 128).
// PUBLIC-SDK: Configurable SME SVL (128..=2048 bits) API for embedders and tests.
pub fn set_svl_bits(cpu: &mut CpuState, bits: usize) -> Result<(), String> {
    if !(128..=2048).contains(&bits) || !bits.is_multiple_of(128) {
        return Err(format!(
            "invalid SME SVL {bits} bits (must be 128..=2048 in 128-bit increments)"
        ));
    }
    write_u32_state(cpu, OFF_SVL_BYTES, (bits / 8) as u32);
    Ok(())
}

/// Return current `SVCR` (`bit 0` = `SM`, `bit 1` = `ZA`).
#[must_use]
pub fn read_svcr(cpu: &CpuState) -> u64 {
    read_u64_state(cpu, OFF_SVCR) & 0x3
}

/// Active vector length in bytes (`SVL` when `SVCR.SM == 1`, otherwise `VL`).
#[must_use]
pub fn active_vl_bytes(cpu: &CpuState) -> usize {
    if (read_svcr(cpu) & SVCR_SM_BIT) != 0 {
        svl_bytes(cpu)
    } else {
        vl_bytes(cpu)
    }
}

fn read_arch_z32(cpu: &CpuState, isa: &IsaInfo, idx: usize) -> ([u8; 32], usize) {
    let mut cur = [0u8; 32];
    if let Some(vn) = isa.registers.varnode_by_name(Z_NAMES[idx])
        && vn.size == 32
        && let Ok(val) = cpu.read_varnode(vn)
    {
        cur.copy_from_slice(&val.as_le_bytes()[..32]);
        return (cur, 32);
    }
    if let Some(vn) = isa.registers.varnode_by_name(Q_NAMES[idx])
        && vn.size == 16
        && let Ok(val) = cpu.read_varnode(vn)
    {
        cur[..16].copy_from_slice(&val.as_le_bytes()[..16]);
        return (cur, 16);
    }
    (cur, 0)
}

/// Read full SVE vector register `Z[idx]` (`0..32`), synchronizing any external NEON/FP edits.
// PUBLIC-SDK: Read-only SVE Z0..Z31 architectural state accessor for embedders and tests.
#[must_use]
pub fn read_z(cpu: &CpuState, isa: &IsaInfo, idx: usize) -> [u8; MAX_SVE_VL_BYTES] {
    read_z_checked(cpu, isa, idx).0
}

fn read_z_checked(cpu: &CpuState, isa: &IsaInfo, idx: usize) -> ([u8; MAX_SVE_VL_BYTES], bool) {
    let i = idx & 31;
    let mut out = [0u8; MAX_SVE_VL_BYTES];
    cpu.reg_file.read_raw(
        SVE_STATE_SPACE,
        OFF_Z + (i as u64) * (MAX_SVE_VL_BYTES as u64),
        &mut out,
    );
    let (cur, sync_len) = read_arch_z32(cpu, isa, i);
    if sync_len > 0 {
        let mut last = [0u8; 32];
        cpu.reg_file
            .read_raw(SVE_STATE_SPACE, OFF_LAST_Z32 + (i as u64) * 32, &mut last);
        if sync_len == 32 && cur[..16] != last[..16] && cur[16..32] == last[16..32] {
            // A NEON/scalar-FP write updated `q[i]` without clearing architectural `z[i][16..32]`:
            // per ARMv8 SVE semantics, NEON/FP writes zero all upper bytes `[16..VL]`.
            out[..16].copy_from_slice(&cur[..16]);
            out[16..].fill(0);
            return (out, true);
        }
        if cur[..sync_len] != last[..sync_len] {
            out[..sync_len].copy_from_slice(&cur[..sync_len]);
            if sync_len == 16 || cur[16..32] == [0u8; 16] {
                out[sync_len..].fill(0);
            }
            return (out, true);
        }
    }
    (out, false)
}

/// Synchronize `Z[idx]` with any external NEON/FP write, persisting upper-zeroing to `CpuState`.
pub(super) fn read_z_sync(cpu: &mut CpuState, isa: &IsaInfo, idx: usize) -> [u8; MAX_SVE_VL_BYTES] {
    let (out, dirty) = read_z_checked(cpu, isa, idx);
    if dirty {
        let vl = active_vl_bytes(cpu);
        write_z(cpu, isa, idx, &out[..vl]);
    }
    out
}

/// Write SVE vector register `Z[idx]` (`0..32`) with active length `vl`, syncing `q`/`z` aliases.
pub fn write_z(cpu: &mut CpuState, isa: &IsaInfo, idx: usize, data: &[u8]) {
    let i = idx & 31;
    let vl = active_vl_bytes(cpu);
    let mut buf = [0u8; MAX_SVE_VL_BYTES];
    let n = data.len().min(vl);
    buf[..n].copy_from_slice(&data[..n]);
    cpu.reg_file.write_raw(
        SVE_STATE_SPACE,
        OFF_Z + (i as u64) * (MAX_SVE_VL_BYTES as u64),
        &buf,
    );
    let mut synced = [0u8; 32];
    let sl = vl.min(32);
    synced[..sl].copy_from_slice(&buf[..sl]);
    if let Some(vn) = isa.registers.varnode_by_name(Z_NAMES[i])
        && vn.size == 32
        && let Ok(val) = Value::from_le_bytes(&synced)
    {
        let _ok = cpu.write_varnode(vn, &val);
    } else if let Some(vn) = isa.registers.varnode_by_name(Q_NAMES[i])
        && vn.size == 16
        && let Ok(val) = Value::from_le_bytes(&synced[..16])
    {
        let _ok = cpu.write_varnode(vn, &val);
    }
    cpu.reg_file
        .write_raw(SVE_STATE_SPACE, OFF_LAST_Z32 + (i as u64) * 32, &synced);
}

/// Read predicate register `P[idx]` (`0..16`, up to 32 bytes).
#[must_use]
pub fn read_p(cpu: &CpuState, idx: usize) -> [u8; MAX_SVE_PL_BYTES] {
    let mut out = [0u8; MAX_SVE_PL_BYTES];
    cpu.reg_file.read_raw(
        SVE_STATE_SPACE,
        OFF_P + ((idx & 15) as u64) * (MAX_SVE_PL_BYTES as u64),
        &mut out,
    );
    out
}

/// Write predicate register `P[idx]` (`0..16`), syncing architectural `p0..p15` if present.
pub fn write_p(cpu: &mut CpuState, isa: &IsaInfo, idx: usize, data: &[u8]) {
    let i = idx & 15;
    let pl = active_vl_bytes(cpu) / 8;
    let mut buf = [0u8; MAX_SVE_PL_BYTES];
    let n = data.len().min(pl);
    buf[..n].copy_from_slice(&data[..n]);
    cpu.reg_file.write_raw(
        SVE_STATE_SPACE,
        OFF_P + (i as u64) * (MAX_SVE_PL_BYTES as u64),
        &buf,
    );
    if let Some(vn) = isa.registers.varnode_by_name(P_NAMES[i]) {
        let w = (vn.size as usize).min(MAX_SVE_PL_BYTES);
        if w > 0
            && let Ok(val) = Value::from_le_bytes(&buf[..w])
        {
            let _ok = cpu.write_varnode(vn, &val);
        }
    }
}

/// Read the First-Fault Register (`FFR`).
#[must_use]
pub fn read_ffr(cpu: &CpuState) -> [u8; MAX_SVE_PL_BYTES] {
    let mut out = [0u8; MAX_SVE_PL_BYTES];
    cpu.reg_file.read_raw(SVE_STATE_SPACE, OFF_FFR, &mut out);
    out
}

/// Write the First-Fault Register (`FFR`).
pub fn write_ffr(cpu: &mut CpuState, isa: &IsaInfo, data: &[u8]) {
    let pl = active_vl_bytes(cpu) / 8;
    let mut buf = [0u8; MAX_SVE_PL_BYTES];
    let n = data.len().min(pl);
    buf[..n].copy_from_slice(&data[..n]);
    cpu.reg_file.write_raw(SVE_STATE_SPACE, OFF_FFR, &buf);
    if let Some(vn) = isa.registers.varnode_by_name("ffr") {
        let w = (vn.size as usize).min(MAX_SVE_PL_BYTES);
        if w > 0
            && let Ok(val) = Value::from_le_bytes(&buf[..w])
        {
            let _ok = cpu.write_varnode(vn, &val);
        }
    }
}

/// Read one row (`SVL` bytes) of SME `ZA` storage at `row_idx` (`0..SVL`).
#[must_use]
pub fn read_za_row(cpu: &CpuState, row_idx: usize) -> Vec<u8> {
    let svl = svl_bytes(cpu);
    let mut row = vec![0u8; svl];
    if row_idx < svl {
        let off = OFF_ZA + (row_idx as u64) * (MAX_SVE_VL_BYTES as u64);
        cpu.reg_file.read_raw(SVE_STATE_SPACE, off, &mut row);
    }
    row
}

fn write_za_row(cpu: &mut CpuState, row_idx: usize, row: &[u8]) {
    let svl = svl_bytes(cpu);
    if row_idx < svl {
        let off = OFF_ZA + (row_idx as u64) * (MAX_SVE_VL_BYTES as u64);
        cpu.reg_file
            .write_raw(SVE_STATE_SPACE, off, &row[..row.len().min(svl)]);
    }
}

fn zero_all_sve_regs(cpu: &mut CpuState, isa: &IsaInfo) {
    let zeros = [0u8; MAX_SVE_VL_BYTES];
    for i in 0..32 {
        write_z(cpu, isa, i, &zeros);
    }
    let pzeros = [0u8; MAX_SVE_PL_BYTES];
    for i in 0..16 {
        write_p(cpu, isa, i, &pzeros);
    }
    write_ffr(cpu, isa, &pzeros);
}

fn zero_za_all(cpu: &mut CpuState) {
    let svl = svl_bytes(cpu);
    let zeros = [0u8; MAX_SVE_VL_BYTES];
    for r in 0..svl {
        write_za_row(cpu, r, &zeros[..svl]);
    }
}

fn set_svcr(cpu: &mut CpuState, isa: &IsaInfo, new_val: u64) {
    let old = read_svcr(cpu);
    let masked = new_val & 0x3;
    write_u64_state(cpu, OFF_SVCR, masked);
    if isa.registers.by_name("svcr").is_some() {
        let _ok = cpu.set_reg(isa, "svcr", u128::from(masked));
    }
    if ((old ^ masked) & SVCR_SM_BIT) != 0 {
        zero_all_sve_regs(cpu, isa);
    }
    if (old & SVCR_ZA_BIT) == 0 && (masked & SVCR_ZA_BIT) != 0 {
        zero_za_all(cpu);
    }
}

pub(super) fn read_x_or_sp(cpu: &CpuState, isa: &IsaInfo, idx: usize) -> u64 {
    let name = if idx < 31 { X_NAMES[idx] } else { "sp" };
    cpu.get_reg(isa, name).unwrap_or(0) as u64
}

pub(super) fn read_x_or_zero(cpu: &CpuState, isa: &IsaInfo, idx: usize) -> u64 {
    if idx < 31 {
        cpu.get_reg(isa, X_NAMES[idx]).unwrap_or(0) as u64
    } else {
        0
    }
}

pub(super) fn write_x_or_sp(cpu: &mut CpuState, isa: &IsaInfo, idx: usize, val: u64) {
    let name = if idx < 31 { X_NAMES[idx] } else { "sp" };
    let _ok = cpu.set_reg(isa, name, u128::from(val));
}

pub(super) fn write_x_or_discard(cpu: &mut CpuState, isa: &IsaInfo, idx: usize, val: u64) {
    if idx < 31 {
        let _ok = cpu.set_reg(isa, X_NAMES[idx], u128::from(val));
    }
}

#[inline]
pub(super) fn pbit(p: &[u8; MAX_SVE_PL_BYTES], byte_idx: usize) -> bool {
    ((p[byte_idx >> 3] >> (byte_idx & 7)) & 1) != 0
}

#[inline]
pub(super) fn set_pbit(p: &mut [u8; MAX_SVE_PL_BYTES], byte_idx: usize, val: bool) {
    let b = byte_idx >> 3;
    let m = 1u8 << (byte_idx & 7);
    if val {
        p[b] |= m;
    } else {
        p[b] &= !m;
    }
}

#[inline]
pub(super) fn get_elem(buf: &[u8], lane: usize, elem: usize) -> u64 {
    let o = lane * elem;
    let mut b = [0u8; 8];
    b[..elem].copy_from_slice(&buf[o..o + elem]);
    u64::from_le_bytes(b)
}

#[inline]
pub(super) fn put_elem(buf: &mut [u8], lane: usize, elem: usize, v: u64) {
    let o = lane * elem;
    buf[o..o + elem].copy_from_slice(&v.to_le_bytes()[..elem]);
}

#[inline]
pub(super) fn sext_elem(v: u64, elem: usize) -> i64 {
    let shift = 64 - elem * 8;
    ((v << shift) as i64) >> shift
}

#[inline]
pub(super) fn elem_mask(elem: usize) -> u64 {
    if elem >= 8 {
        u64::MAX
    } else {
        (1u64 << (elem * 8)) - 1
    }
}

fn write_nzcv(cpu: &mut CpuState, isa: &IsaInfo, n: bool, z: bool, c: bool, v: bool) {
    let _ng = cpu.set_reg(isa, "NG", u128::from(n));
    let _zr = cpu.set_reg(isa, "ZR", u128::from(z));
    let _cy = cpu.set_reg(isa, "CY", u128::from(c));
    let _ov = cpu.set_reg(isa, "OV", u128::from(v));
    if isa.registers.by_name("nzcv").is_some() {
        let packed = (u64::from(n) << 31)
            | (u64::from(z) << 30)
            | (u64::from(c) << 29)
            | (u64::from(v) << 28);
        let _nz = cpu.set_reg(isa, "nzcv", u128::from(packed));
    }
}

pub(super) fn set_pred_flags(
    cpu: &mut CpuState,
    isa: &IsaInfo,
    pred: &[u8; MAX_SVE_PL_BYTES],
    pg: Option<&[u8; MAX_SVE_PL_BYTES]>,
    vl: usize,
    elem: usize,
) {
    let mut first = false;
    let mut last = false;
    let mut any = false;
    let mut saw_first = false;
    for byte_i in (0..vl).step_by(elem) {
        if pg.is_none_or(|g| pbit(g, byte_i)) {
            let active = pbit(pred, byte_i);
            if !saw_first {
                first = active;
                saw_first = true;
            }
            last = active;
            if active {
                any = true;
            }
        }
    }
    write_nzcv(cpu, isa, first, !any, !last, false);
}

pub(super) fn pattern_count(pat: u32, dim: usize) -> usize {
    match pat {
        0 => {
            if dim == 0 {
                0
            } else {
                1usize << (usize::BITS - 1 - dim.leading_zeros())
            }
        }
        1..=8 => {
            let k = pat as usize;
            if dim >= k { k } else { 0 }
        }
        9 => {
            if dim >= 16 {
                16
            } else {
                0
            }
        }
        10 => {
            if dim >= 32 {
                32
            } else {
                0
            }
        }
        11 => {
            if dim >= 64 {
                64
            } else {
                0
            }
        }
        12 => {
            if dim >= 128 {
                128
            } else {
                0
            }
        }
        13 => {
            if dim >= 256 {
                256
            } else {
                0
            }
        }
        29 => dim - (dim % 4),
        30 => dim - (dim % 3),
        31 => dim,
        _ => 0,
    }
}

pub(super) fn ap_round(rm: RoundingMode) -> Round {
    match rm {
        RoundingMode::NearestTiesToEven => Round::NearestTiesToEven,
        RoundingMode::TowardNegative => Round::TowardNegative,
        RoundingMode::TowardPositive => Round::TowardPositive,
        RoundingMode::TowardZero => Round::TowardZero,
        RoundingMode::NearestTiesToAway => Round::NearestTiesToAway,
    }
}

#[inline]
pub(super) fn fma_f32(a: u32, b: u32, c: u32, r: Round) -> u32 {
    Single::from_bits(u128::from(a))
        .mul_add_r(
            Single::from_bits(u128::from(b)),
            Single::from_bits(u128::from(c)),
            r,
        )
        .value
        .to_bits() as u32
}

#[inline]
pub(super) fn fma_f64(a: u64, b: u64, c: u64, r: Round) -> u64 {
    Double::from_bits(u128::from(a))
        .mul_add_r(
            Double::from_bits(u128::from(b)),
            Double::from_bits(u128::from(c)),
            r,
        )
        .value
        .to_bits() as u64
}

/// Execute one AArch64 SVE, SVE2, or SME instruction word in `args[0]`.
pub(crate) fn handle_sve(
    user_op: UserOpId,
    args: &[Value],
    ctx: &mut UserOpContext<'_>,
) -> Result<UserOpOutcome, EmuExit> {
    let word = args.first().map_or(0, Value::as_u64) as u32;
    let handled = dispatch_sve_sme(word, ctx)?;
    if handled {
        ctx.fidelity
            .record(SVE_OP_NAME, ExecutionFidelity::Architectural);
        Ok(UserOpOutcome::Continue(None))
    } else {
        ctx.fidelity
            .record(SVE_OP_NAME, ExecutionFidelity::Unmodeled);
        Err(EmuExit::UnmodeledOp {
            user_op,
            name: format!("{SVE_OP_NAME}({word:#010x})"),
            addr: ctx.addr,
        })
    }
}

fn dispatch_sve_sme(word: u32, ctx: &mut UserOpContext<'_>) -> Result<bool, EmuExit> {
    // 1. SMSTART / SMSTOP.
    if (word & 0xffff_f8ff) == 0xd503_407f {
        let crm = (word >> 8) & 7;
        if crm < 2 {
            return Ok(false);
        }
        let enable = (crm & 1) != 0;
        let bits = match (crm >> 1) & 3 {
            1 => SVCR_SM_BIT,
            2 => SVCR_ZA_BIT,
            _ => SVCR_SM_BIT | SVCR_ZA_BIT,
        };
        let cur = read_svcr(ctx.cpu);
        let next = if enable { cur | bits } else { cur & !bits };
        set_svcr(ctx.cpu, ctx.isa, next);
        return Ok(true);
    }
    // 2. MRS / MSR SVCR.
    if (word & 0xffdf_ffe0) == 0xd51b_4240 {
        let rt = (word & 0x1f) as usize;
        if ((word >> 21) & 1) != 0 {
            let v = read_svcr(ctx.cpu);
            write_x_or_discard(ctx.cpu, ctx.isa, rt, v);
        } else {
            let v = read_x_or_zero(ctx.cpu, ctx.isa, rt);
            set_svcr(ctx.cpu, ctx.isa, v);
        }
        return Ok(true);
    }
    // 3. SME outer product, ZERO {za}, MOVA, LD1/ST1 ZA.
    if (word & 0x9e00_0000) == 0x8000_0000 {
        return exec_sme(word, ctx);
    }
    // 4. SVE / SVE2 space (`bits [28:25] == 0b0010`).
    match word >> 24 {
        0x04 => super::sve_int::exec_sve_04(word, ctx),
        0x05 => super::sve_int::exec_sve_05(word, ctx),
        0x24 => super::sve_int::exec_sve_24(word, ctx),
        0x25 => super::sve_int::exec_sve_25(word, ctx),
        0x44 => super::sve_int::exec_sve_44(word, ctx),
        0x45 => super::sve_int::exec_sve_45(word, ctx),
        0x65 => super::sve_fp_mem::exec_sve_65(word, ctx),
        0x85 => super::sve_fp_mem::exec_sve_ldr_str(word, false, ctx),
        0xa4 | 0xa5 => super::sve_fp_mem::exec_sve_ld1(word, ctx),
        0xe4 | 0xe5 => super::sve_fp_mem::exec_sve_st1(word, ctx),
        _ => Ok(false),
    }
}

fn decode_tile_and_imm(size: u32, raw: u32) -> (usize, usize) {
    match size {
        0 => (0, (raw & 0xf) as usize),
        1 => (((raw >> 3) & 1) as usize, (raw & 7) as usize),
        2 => (((raw >> 2) & 3) as usize, (raw & 3) as usize),
        _ => (((raw >> 1) & 7) as usize, (raw & 1) as usize),
    }
}

fn exec_sme(word: u32, ctx: &mut UserOpContext<'_>) -> Result<bool, EmuExit> {
    let svl = svl_bytes(ctx.cpu);
    // ZERO {za}
    if (word & 0xffff_ff00) == 0xc008_0000 {
        let imm8 = word & 0xff;
        let zeros = [0u8; MAX_SVE_VL_BYTES];
        for r in 0..svl {
            if ((imm8 >> (r & 7)) & 1) != 0 {
                write_za_row(ctx.cpu, r, &zeros[..svl]);
            }
        }
        return Ok(true);
    }
    // FMOPA / FMOPS (FP32 & FP64)
    if (word & 0xffa0_0008) == 0x8080_0000 {
        let is_f64 = ((word >> 22) & 1) != 0;
        let elem = if is_f64 { 8usize } else { 4usize };
        let zm_idx = ((word >> 16) & 0x1f) as usize;
        let pm_idx = ((word >> 13) & 7) as usize;
        let pn_idx = ((word >> 10) & 7) as usize;
        let zn_idx = ((word >> 5) & 0x1f) as usize;
        let is_sub = ((word >> 4) & 1) != 0;
        let tile = (word & if is_f64 { 7 } else { 3 }) as usize;
        let zn = read_z_sync(ctx.cpu, ctx.isa, zn_idx);
        let zm = read_z_sync(ctx.cpu, ctx.isa, zm_idx);
        let pn = read_p(ctx.cpu, pn_idx);
        let pm = read_p(ctx.cpu, pm_idx);
        let round = ap_round(ctx.cpu.fp.rounding_mode);
        let dim = svl / elem;
        for i in 0..dim {
            if !pbit(&pn, i * elem) {
                continue;
            }
            let row_idx = i * elem + tile;
            let mut row = read_za_row(ctx.cpu, row_idx);
            for j in 0..dim {
                if !pbit(&pm, j * elem) {
                    continue;
                }
                if is_f64 {
                    let mut a = get_elem(&zn, i, 8);
                    let b = get_elem(&zm, j, 8);
                    let acc = get_elem(&row, j, 8);
                    if is_sub {
                        a ^= 1u64 << 63;
                    }
                    put_elem(&mut row, j, 8, fma_f64(a, b, acc, round));
                } else {
                    let mut a = get_elem(&zn, i, 4) as u32;
                    let b = get_elem(&zm, j, 4) as u32;
                    let acc = get_elem(&row, j, 4) as u32;
                    if is_sub {
                        a ^= 1u32 << 31;
                    }
                    put_elem(&mut row, j, 4, u64::from(fma_f32(a, b, acc, round)));
                }
            }
            write_za_row(ctx.cpu, row_idx, &row);
        }
        return Ok(true);
    }
    // MOVA tile <-> Z
    if (word & 0xff3d_0000) == 0xc000_0000 {
        let size = (word >> 22) & 3;
        let elem = 1usize << size;
        let dim = svl / elem;
        let to_z = ((word >> 17) & 1) != 0;
        let is_vert = ((word >> 15) & 1) != 0;
        let rv = 12 + (((word >> 13) & 3) as usize);
        let pg = read_p(ctx.cpu, ((word >> 10) & 7) as usize);
        let base_idx = (read_x_or_zero(ctx.cpu, ctx.isa, rv) as u32) as usize;
        if to_z {
            let zd = (word & 0x1f) as usize;
            let (tile, imm) = decode_tile_and_imm(size, (word >> 5) & 0x1f);
            let slice = base_idx.wrapping_add(imm) % dim;
            let mut z = read_z_sync(ctx.cpu, ctx.isa, zd);
            if !is_vert {
                let row = read_za_row(ctx.cpu, slice * elem + tile);
                for k in 0..dim {
                    if pbit(&pg, k * elem) {
                        z[k * elem..(k + 1) * elem].copy_from_slice(&row[k * elem..(k + 1) * elem]);
                    }
                }
            } else {
                for k in 0..dim {
                    if pbit(&pg, k * elem) {
                        let row = read_za_row(ctx.cpu, k * elem + tile);
                        z[k * elem..(k + 1) * elem]
                            .copy_from_slice(&row[slice * elem..(slice + 1) * elem]);
                    }
                }
            }
            write_z(ctx.cpu, ctx.isa, zd, &z[..svl]);
        } else {
            let zn = ((word >> 5) & 0x1f) as usize;
            let (tile, imm) = decode_tile_and_imm(size, word & 0x1f);
            let slice = base_idx.wrapping_add(imm) % dim;
            let z = read_z_sync(ctx.cpu, ctx.isa, zn);
            if !is_vert {
                let row_idx = slice * elem + tile;
                let mut row = read_za_row(ctx.cpu, row_idx);
                for k in 0..dim {
                    if pbit(&pg, k * elem) {
                        row[k * elem..(k + 1) * elem].copy_from_slice(&z[k * elem..(k + 1) * elem]);
                    }
                }
                write_za_row(ctx.cpu, row_idx, &row);
            } else {
                for k in 0..dim {
                    if pbit(&pg, k * elem) {
                        let row_idx = k * elem + tile;
                        let mut row = read_za_row(ctx.cpu, row_idx);
                        row[slice * elem..(slice + 1) * elem]
                            .copy_from_slice(&z[k * elem..(k + 1) * elem]);
                        write_za_row(ctx.cpu, row_idx, &row);
                    }
                }
            }
        }
        return Ok(true);
    }
    // LD1/ST1 ZA tile slice
    if (word & 0xff00_0010) == 0xe000_0000 {
        let size = (word >> 22) & 3;
        let elem = 1usize << size;
        let dim = svl / elem;
        let is_store = ((word >> 21) & 1) != 0;
        let rm = ((word >> 16) & 0x1f) as usize;
        let is_vert = ((word >> 15) & 1) != 0;
        let rv = 12 + (((word >> 13) & 3) as usize);
        let pg = read_p(ctx.cpu, ((word >> 10) & 7) as usize);
        let rn = ((word >> 5) & 0x1f) as usize;
        let (tile, imm) = decode_tile_and_imm(size, word & 0xf);
        let slice =
            ((read_x_or_zero(ctx.cpu, ctx.isa, rv) as u32) as usize).wrapping_add(imm) % dim;
        let base = read_x_or_sp(ctx.cpu, ctx.isa, rn)
            .wrapping_add(read_x_or_zero(ctx.cpu, ctx.isa, rm) << size);
        let sp = ctx.isa.default_space;

        if is_store {
            for k in 0..dim {
                if !pbit(&pg, k * elem) {
                    continue;
                }
                let (row_idx, col) = if is_vert {
                    (k * elem + tile, slice)
                } else {
                    (slice * elem + tile, k)
                };
                let row = read_za_row(ctx.cpu, row_idx);
                let ea = base.wrapping_add((k * elem) as u64);
                ctx.mmu
                    .write_bytes(Address::new(sp, ea), &row[col * elem..(col + 1) * elem])
                    .map_err(|f| f.into_emu_exit())?;
            }
        } else {
            let mut loaded = vec![0u8; svl];
            for k in 0..dim {
                if pbit(&pg, k * elem) {
                    let ea = base.wrapping_add((k * elem) as u64);
                    ctx.mmu
                        .read_bytes(Address::new(sp, ea), &mut loaded[k * elem..(k + 1) * elem])
                        .map_err(|f| f.into_emu_exit())?;
                }
            }
            if !is_vert {
                write_za_row(ctx.cpu, slice * elem + tile, &loaded);
            } else {
                for k in 0..dim {
                    let row_idx = k * elem + tile;
                    let mut row = read_za_row(ctx.cpu, row_idx);
                    row[slice * elem..(slice + 1) * elem]
                        .copy_from_slice(&loaded[k * elem..(k + 1) * elem]);
                    write_za_row(ctx.cpu, row_idx, &row);
                }
            }
        }
        return Ok(true);
    }
    Ok(false)
}

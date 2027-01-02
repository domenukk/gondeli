// SPDX-License-Identifier: MIT OR Apache-2.0
//! Architectural ARMv8.5 MTE2 (`FEAT_MTE` / `FEAT_MTE2`) execution handler (`aarch64_mte2_exec`).
//!
//! Wires `IRG`, `GMI`, `ADDG`, `SUBG`, `SUBP`, `SUBPS`, `STG`, `STZG`, `ST2G`, `STZ2G`, `STGP`,
//! `LDG`, `LDGM`, `STGM`, `STZGM`, and `GCR_EL1`/`RGSR_EL1`/`TFSR_EL1`/`TFSRE0_EL1` directly
//! into [`crate::SoftMmu`]'s 16-byte granule allocation tag table and snapshotable [`CpuState`].

use gndli_core::{Address, AddressSpaceId};
use gndli_sleigh::{ExecutionFidelity, IsaInfo, UserOpId};

use crate::error::{EmuExit, MemAccessFault, MemFaultKind};
use crate::mem::{MTE_GRANULE_SIZE, mte_ptr_tag, mte_strip_tag, mte_tag_ptr};
use crate::overlay_handlers::{UserOpContext, UserOpOutcome, splitmix64};
use crate::state::CpuState;
use crate::value::Value;

const MTE2_OP_NAME: &str = "aarch64_mte2_exec";

/// Private synthetic address space inside `CpuState::reg_file` for MTE2 system registers
/// (automatically preserved across `Clone`, `EmuSnapshot`, `serde`, and `arch_digest`).
const MTE2_STATE_SPACE: AddressSpaceId = AddressSpaceId(0xff53);
const OFF_GCR_EL1: u64 = 0;
const OFF_RGSR_EL1: u64 = 8;
const OFF_TFSR_EL1: u64 = 16;
const OFF_TFSRE0_EL1: u64 = 24;

const SYSREG_GCR_EL1: u16 = 0xc086;
const SYSREG_RGSR_EL1: u16 = 0xc085;
const SYSREG_TFSR_EL1: u16 = 0xc2b0;
const SYSREG_TFSRE0_EL1: u16 = 0xc2b1;

const ADDR56_MASK: u64 = 0x00ff_ffff_ffff_ffff;
const TOP4_MASK: u64 = 0xf000_0000_0000_0000;
const TOP8_MASK: u64 = 0xff00_0000_0000_0000;
const GCR_RRND_BIT: u64 = 1 << 16;
const DEFAULT_LFSR_SEED: u16 = 0xace1;

const X_NAMES: [&str; 31] = [
    "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13", "x14",
    "x15", "x16", "x17", "x18", "x19", "x20", "x21", "x22", "x23", "x24", "x25", "x26", "x27",
    "x28", "x29", "x30",
];

fn read_state_u64(cpu: &CpuState, off: u64) -> u64 {
    let mut b = [0u8; 8];
    cpu.reg_file.read_raw(MTE2_STATE_SPACE, off, &mut b);
    u64::from_le_bytes(b)
}

fn write_state_u64(cpu: &mut CpuState, off: u64, val: u64) {
    cpu.reg_file
        .write_raw(MTE2_STATE_SPACE, off, &val.to_le_bytes());
}

/// Read `GCR_EL1` (bits `[15:0]` = `Exclude`, bit `16` = `RRND`).
#[must_use]
pub fn gcr_el1(cpu: &CpuState) -> u64 {
    read_state_u64(cpu, OFF_GCR_EL1)
}

/// Write `GCR_EL1` (masking to architectural bits `[16:0]`).
pub fn set_gcr_el1(cpu: &mut CpuState, val: u64) {
    write_state_u64(cpu, OFF_GCR_EL1, val & 0x1_ffff);
}

/// Read `RGSR_EL1` (bits `[3:0]` = `TAG`, bits `[23:8]` = `SEED`).
#[must_use]
pub fn rgsr_el1(cpu: &CpuState) -> u64 {
    read_state_u64(cpu, OFF_RGSR_EL1)
}

/// Write `RGSR_EL1` (masking to architectural bits `[23:8]` and `[3:0]`).
pub fn set_rgsr_el1(cpu: &mut CpuState, val: u64) {
    write_state_u64(cpu, OFF_RGSR_EL1, val & 0x00ff_ff0f);
}

/// Read `TFSR_EL1` (asynchronous tag check fault status for EL1).
#[must_use]
pub fn tfsr_el1(cpu: &CpuState) -> u64 {
    read_state_u64(cpu, OFF_TFSR_EL1)
}

/// Write `TFSR_EL1`.
pub fn set_tfsr_el1(cpu: &mut CpuState, val: u64) {
    write_state_u64(cpu, OFF_TFSR_EL1, val & 0x3);
}

/// Read `TFSRE0_EL1` (asynchronous tag check fault status for EL0).
#[must_use]
pub fn tfsre0_el1(cpu: &CpuState) -> u64 {
    read_state_u64(cpu, OFF_TFSRE0_EL1)
}

/// Write `TFSRE0_EL1`.
pub fn set_tfsre0_el1(cpu: &mut CpuState, val: u64) {
    write_state_u64(cpu, OFF_TFSRE0_EL1, val & 0x3);
}

fn read_x_or_sp(cpu: &CpuState, isa: &IsaInfo, idx: usize) -> u64 {
    let name = if idx < 31 { X_NAMES[idx] } else { "sp" };
    cpu.get_reg(isa, name).unwrap_or(0) as u64
}

fn read_x_or_zero(cpu: &CpuState, isa: &IsaInfo, idx: usize) -> u64 {
    if idx < 31 {
        cpu.get_reg(isa, X_NAMES[idx]).unwrap_or(0) as u64
    } else {
        0
    }
}

fn write_x_or_sp(cpu: &mut CpuState, isa: &IsaInfo, idx: usize, val: u64) {
    let name = if idx < 31 { X_NAMES[idx] } else { "sp" };
    let _ok = cpu.set_reg(isa, name, u128::from(val));
}

fn write_x_or_discard(cpu: &mut CpuState, isa: &IsaInfo, idx: usize, val: u64) {
    if idx < 31 {
        let _ok = cpu.set_reg(isa, X_NAMES[idx], u128::from(val));
    }
}

#[inline]
fn add_addr_keep_top8(base: u64, offset: i64) -> u64 {
    let lo = (base & ADDR56_MASK).wrapping_add(offset as u64) & ADDR56_MASK;
    (base & TOP8_MASK) | lo
}

/// Execute one ARMv8.5 MTE2 instruction encoded in `args[0]`.
pub(crate) fn handle_mte2(
    user_op: UserOpId,
    args: &[Value],
    ctx: &mut UserOpContext<'_>,
) -> Result<UserOpOutcome, EmuExit> {
    let word = args.first().map_or(0, Value::as_u64) as u32;
    let rd = (word & 0x1f) as usize;
    let rn = ((word >> 5) & 0x1f) as usize;
    let rm = ((word >> 16) & 0x1f) as usize;

    // 1. IRG Xd|SP, Xn|SP{, Xm}
    if (word & 0xffe0_fc00) == 0x9ac0_1000 {
        let base = read_x_or_sp(ctx.cpu, ctx.isa, rn);
        let xm = read_x_or_zero(ctx.cpu, ctx.isa, rm);
        let tag = choose_non_excluded_tag(ctx.cpu, xm as u16);
        write_x_or_sp(ctx.cpu, ctx.isa, rd, mte_tag_ptr(base, tag));
        ctx.fidelity
            .record(MTE2_OP_NAME, ExecutionFidelity::Architectural);
        return Ok(UserOpOutcome::Continue(None));
    }

    // 2. GMI Xd, Xn|SP, Xm
    if (word & 0xffe0_fc00) == 0x9ac0_1400 {
        let base = read_x_or_sp(ctx.cpu, ctx.isa, rn);
        let xm = read_x_or_zero(ctx.cpu, ctx.isa, rm);
        let tag = mte_ptr_tag(base);
        let res = (xm & 0xffff) | (1u64 << tag);
        write_x_or_discard(ctx.cpu, ctx.isa, rd, res);
        ctx.fidelity
            .record(MTE2_OP_NAME, ExecutionFidelity::Architectural);
        return Ok(UserOpOutcome::Continue(None));
    }

    // 3. SUBP / SUBPS Xd, Xn|SP, Xm|SP
    if (word & 0xdfe0_fc00) == 0x9ac0_0000 {
        let set_flags = ((word >> 29) & 1) != 0;
        let a = mte_strip_tag(read_x_or_sp(ctx.cpu, ctx.isa, rn));
        let b = mte_strip_tag(read_x_or_sp(ctx.cpu, ctx.isa, rm));
        let res = a.wrapping_sub(b);
        write_x_or_discard(ctx.cpu, ctx.isa, rd, res);
        if set_flags {
            let n = (res >> 63) & 1;
            let z = u64::from(res == 0);
            let c = u64::from(a >= b);
            let v = u64::from((a as i64).overflowing_sub(b as i64).1);
            write_nzcv(ctx.cpu, ctx.isa, n, z, c, v);
        }
        ctx.fidelity
            .record(MTE2_OP_NAME, ExecutionFidelity::Architectural);
        return Ok(UserOpOutcome::Continue(None));
    }

    // 4. ADDG / SUBG Xd|SP, Xn|SP, #uimm6, #uimm4
    if (word & 0xbfc0_c000) == 0x9180_0000 {
        let is_sub = ((word >> 30) & 1) != 0;
        let base = read_x_or_sp(ctx.cpu, ctx.isa, rn);
        let uimm6 = u64::from((word >> 16) & 0x3f) * MTE_GRANULE_SIZE;
        let uimm4 = ((word >> 10) & 0xf) as u8;
        let start_tag = mte_ptr_tag(base);
        let (addr56, new_tag) = if is_sub {
            (
                (base & ADDR56_MASK).wrapping_sub(uimm6) & ADDR56_MASK,
                start_tag.wrapping_sub(uimm4) & 0x0f,
            )
        } else {
            (
                (base & ADDR56_MASK).wrapping_add(uimm6) & ADDR56_MASK,
                start_tag.wrapping_add(uimm4) & 0x0f,
            )
        };
        let res = (base & TOP4_MASK) | (u64::from(new_tag) << 56) | addr56;
        write_x_or_sp(ctx.cpu, ctx.isa, rd, res);
        ctx.fidelity
            .record(MTE2_OP_NAME, ExecutionFidelity::Architectural);
        return Ok(UserOpOutcome::Continue(None));
    }

    // 5. STG / STZG / ST2G / STZ2G / LDG / STZGM / STGM / LDGM (`0xd920_0000` family)
    if (word & 0xff20_0000) == 0xd920_0000 {
        return exec_tag_mem_op(user_op, word, rd, rn, ctx);
    }

    // 6. STGP Xt, Xt2, [Xn|SP, #simm7] (post, offset, pre)
    let top10 = word & 0xffc0_0000;
    if matches!(top10, 0x6880_0000 | 0x6900_0000 | 0x6980_0000) {
        return exec_stgp(word, rd, rn, ctx);
    }

    // 7. MRS / MSR GCR_EL1, RGSR_EL1, TFSR_EL1, TFSRE0_EL1
    if (word & 0xffd0_0000) == 0xd510_0000 {
        return exec_mte_sysreg(user_op, word, rd, ctx);
    }

    ctx.fidelity
        .record(MTE2_OP_NAME, ExecutionFidelity::Unmodeled);
    Err(EmuExit::UnmodeledOp {
        user_op,
        name: MTE2_OP_NAME.to_string(),
        addr: ctx.addr,
    })
}

fn choose_non_excluded_tag(cpu: &mut CpuState, op_exclude: u16) -> u8 {
    let gcr = gcr_el1(cpu);
    let exclude = ((gcr & 0xffff) as u16) | op_exclude;
    if exclude == 0xffff {
        return 0;
    }
    let rgsr = rgsr_el1(cpu);
    let cur_seed = ((rgsr >> 8) & 0xffff) as u16;
    let cur_tag = (rgsr & 0xf) as u8;
    let (candidate, next_seed) = if (gcr & GCR_RRND_BIT) != 0 {
        let mixed = splitmix64(
            (u64::from(cur_seed) << 16)
                ^ u64::from(cur_tag)
                ^ cpu.icount.wrapping_mul(0x517c_c1b7_2722_0a95),
        );
        ((mixed & 0xf) as u8, ((mixed >> 4) & 0xffff) as u16)
    } else {
        let mut lfsr = if cur_seed == 0 {
            DEFAULT_LFSR_SEED ^ u16::from(cur_tag)
        } else {
            cur_seed
        };
        if lfsr == 0 {
            lfsr = DEFAULT_LFSR_SEED;
        }
        let mut nibble = 0u8;
        for bit in 0..4u8 {
            let fb = (lfsr & 1) ^ ((lfsr >> 2) & 1) ^ ((lfsr >> 3) & 1) ^ ((lfsr >> 5) & 1);
            lfsr = (lfsr >> 1) | (fb << 15);
            nibble |= ((lfsr & 1) as u8) << bit;
        }
        (nibble, lfsr)
    };

    let mut tag = candidate & 0x0f;
    for step in 0..16u8 {
        let cand = (candidate.wrapping_add(step)) & 0x0f;
        if ((exclude >> cand) & 1) == 0 {
            tag = cand;
            break;
        }
    }
    let next_rgsr = (u64::from(next_seed) << 8) | u64::from(tag);
    set_rgsr_el1(cpu, next_rgsr);
    tag
}

fn write_nzcv(cpu: &mut CpuState, isa: &IsaInfo, n: u64, z: u64, c: u64, v: u64) {
    let _ng = cpu.set_reg(isa, "NG", u128::from(n));
    let _zr = cpu.set_reg(isa, "ZR", u128::from(z));
    let _cy = cpu.set_reg(isa, "CY", u128::from(c));
    let _ov = cpu.set_reg(isa, "OV", u128::from(v));
    if isa.registers.by_name("nzcv").is_some() {
        let packed = (n << 31) | (z << 30) | (c << 29) | (v << 28);
        let _nz = cpu.set_reg(isa, "nzcv", u128::from(packed));
    }
}

fn exec_tag_mem_op(
    user_op: UserOpId,
    word: u32,
    rt: usize,
    rn: usize,
    ctx: &mut UserOpContext<'_>,
) -> Result<UserOpOutcome, EmuExit> {
    let opc = (word >> 22) & 3;
    let op2 = (word >> 10) & 3;
    let sp = ctx.isa.default_space;

    // Bulk operations (`LDGM`, `STGM`, `STZGM`) and `LDG` (`op2 == 0`).
    if op2 == 0 {
        if opc == 1 {
            // LDG Xt, [Xn|SP, #simm9]
            let raw9 = (word >> 12) & 0x1ff;
            let simm = ((i32::from_ne_bytes((raw9 << 23).to_ne_bytes()) >> 23) as i64)
                * (MTE_GRANULE_SIZE as i64);
            let ea = add_addr_keep_top8(read_x_or_sp(ctx.cpu, ctx.isa, rn), simm);
            let tag = ctx.mmu.get_granule_tag(Address::new(sp, ea));
            let cur = read_x_or_zero(ctx.cpu, ctx.isa, rt);
            write_x_or_discard(ctx.cpu, ctx.isa, rt, mte_tag_ptr(cur, tag));
            ctx.fidelity
                .record(MTE2_OP_NAME, ExecutionFidelity::Architectural);
            return Ok(UserOpOutcome::Continue(None));
        }
        if (word & 0x001f_f000) != 0 {
            ctx.fidelity
                .record(MTE2_OP_NAME, ExecutionFidelity::Unmodeled);
            return Err(EmuExit::UnmodeledOp {
                user_op,
                name: MTE2_OP_NAME.to_string(),
                addr: ctx.addr,
            });
        }
        return exec_bulk_tag_op(opc, rt, rn, ctx);
    }

    // STG (0), STZG (1), ST2G (2), STZ2G (3).
    let raw9 = (word >> 12) & 0x1ff;
    let simm =
        ((i32::from_ne_bytes((raw9 << 23).to_ne_bytes()) >> 23) as i64) * (MTE_GRANULE_SIZE as i64);
    let base = read_x_or_sp(ctx.cpu, ctx.isa, rn);
    let wb_addr = add_addr_keep_top8(base, simm);
    let ea = if op2 == 1 { base } else { wb_addr };
    let xt = read_x_or_sp(ctx.cpu, ctx.isa, rt);
    let tag = mte_ptr_tag(xt);
    let granules: usize = if opc >= 2 { 2 } else { 1 };
    let byte_len = granules * (MTE_GRANULE_SIZE as usize);
    let raw_untagged = mte_strip_tag(ea);
    if (raw_untagged & (MTE_GRANULE_SIZE - 1)) != 0 {
        return Err(MemAccessFault::Fault {
            addr: Address::new(sp, ea),
            kind: MemFaultKind::Misaligned,
        }
        .into_emu_exit());
    }
    let untagged = raw_untagged;
    let is_zero = (opc & 1) != 0;

    if is_zero {
        let mut prev_tags = [0u8; 2];
        for (i, slot) in prev_tags.iter_mut().enumerate().take(granules) {
            let g_addr = Address::new(sp, untagged.wrapping_add((i as u64) * MTE_GRANULE_SIZE));
            *slot = ctx.mmu.get_granule_tag(g_addr);
        }
        ctx.mmu
            .set_granule_tag(Address::new(sp, untagged), byte_len as u64, tag);
        let zeros = [0u8; 32];
        let tagged_addr = Address::new(sp, mte_tag_ptr(untagged, tag));
        if let Err(fault) = ctx.mmu.write_bytes(tagged_addr, &zeros[..byte_len]) {
            for (i, &old_t) in prev_tags.iter().enumerate().take(granules) {
                let g_addr = Address::new(sp, untagged.wrapping_add((i as u64) * MTE_GRANULE_SIZE));
                ctx.mmu.set_granule_tag(g_addr, MTE_GRANULE_SIZE, old_t);
            }
            return Err(fault.into_emu_exit());
        }
    } else {
        ctx.mmu
            .set_granule_tag(Address::new(sp, untagged), byte_len as u64, tag);
    }

    if op2 == 1 || op2 == 3 {
        write_x_or_sp(ctx.cpu, ctx.isa, rn, wb_addr);
    }
    ctx.fidelity
        .record(MTE2_OP_NAME, ExecutionFidelity::Architectural);
    Ok(UserOpOutcome::Continue(None))
}

fn exec_bulk_tag_op(
    opc: u32,
    rt: usize,
    rn: usize,
    ctx: &mut UserOpContext<'_>,
) -> Result<UserOpOutcome, EmuExit> {
    let sp = ctx.isa.default_space;
    let gmid_bs = ctx
        .cpu
        .get_reg(ctx.isa, "gmid_el1")
        .map(|v| (v as u32) & 0xf)
        .unwrap_or(0);
    // ARMv8.5 GMID_EL1.BS: block has `4 << BS` granules (default BS=2 => 16 granules = 256B).
    let bs = if gmid_bs == 0 { 2 } else { gmid_bs.min(2) };
    let granules = 4usize << bs;
    let block_bytes = (granules as u64) * MTE_GRANULE_SIZE;
    let base = mte_strip_tag(read_x_or_sp(ctx.cpu, ctx.isa, rn)) & !(block_bytes - 1);

    match opc {
        // LDGM Xt, [Xn|SP]
        3 => {
            let mut packed = 0u64;
            for i in 0..granules {
                let g_addr = Address::new(sp, base.wrapping_add((i as u64) * MTE_GRANULE_SIZE));
                let tag = u64::from(ctx.mmu.get_granule_tag(g_addr) & 0x0f);
                packed |= tag << (i * 4);
            }
            write_x_or_discard(ctx.cpu, ctx.isa, rt, packed);
        }
        // STGM Xt, [Xn|SP]
        2 => {
            let packed = read_x_or_zero(ctx.cpu, ctx.isa, rt);
            for i in 0..granules {
                let tag = ((packed >> (i * 4)) & 0x0f) as u8;
                let g_addr = Address::new(sp, base.wrapping_add((i as u64) * MTE_GRANULE_SIZE));
                ctx.mmu.set_granule_tag(g_addr, MTE_GRANULE_SIZE, tag);
            }
        }
        // STZGM Xt, [Xn|SP]
        _ => {
            let tag = mte_ptr_tag(read_x_or_zero(ctx.cpu, ctx.isa, rt));
            let mut prev = [0u8; 16];
            for (i, slot) in prev.iter_mut().enumerate().take(granules) {
                let g_addr = Address::new(sp, base.wrapping_add((i as u64) * MTE_GRANULE_SIZE));
                *slot = ctx.mmu.get_granule_tag(g_addr);
            }
            ctx.mmu
                .set_granule_tag(Address::new(sp, base), block_bytes, tag);
            let zeros = [0u8; 256];
            let tagged = Address::new(sp, mte_tag_ptr(base, tag));
            if let Err(fault) = ctx.mmu.write_bytes(tagged, &zeros[..block_bytes as usize]) {
                for (i, &old_t) in prev.iter().enumerate().take(granules) {
                    let g_addr = Address::new(sp, base.wrapping_add((i as u64) * MTE_GRANULE_SIZE));
                    ctx.mmu.set_granule_tag(g_addr, MTE_GRANULE_SIZE, old_t);
                }
                return Err(fault.into_emu_exit());
            }
        }
    }
    ctx.fidelity
        .record(MTE2_OP_NAME, ExecutionFidelity::Architectural);
    Ok(UserOpOutcome::Continue(None))
}

fn exec_stgp(
    word: u32,
    rt: usize,
    rn: usize,
    ctx: &mut UserOpContext<'_>,
) -> Result<UserOpOutcome, EmuExit> {
    let sp = ctx.isa.default_space;
    let rt2 = ((word >> 10) & 0x1f) as usize;
    let mode = (word >> 23) & 3;
    let raw7 = (word >> 15) & 0x7f;
    let simm =
        ((i32::from_ne_bytes((raw7 << 25).to_ne_bytes()) >> 25) as i64) * (MTE_GRANULE_SIZE as i64);
    let base = read_x_or_sp(ctx.cpu, ctx.isa, rn);
    let wb_addr = add_addr_keep_top8(base, simm);
    let ea = if mode == 1 { base } else { wb_addr };
    let tag = mte_ptr_tag(ea);
    let untagged = mte_strip_tag(ea);
    if (untagged & (MTE_GRANULE_SIZE - 1)) != 0 {
        return Err(MemAccessFault::Fault {
            addr: Address::new(sp, ea),
            kind: MemFaultKind::Misaligned,
        }
        .into_emu_exit());
    }

    let v1 = read_x_or_zero(ctx.cpu, ctx.isa, rt);
    let v2 = read_x_or_zero(ctx.cpu, ctx.isa, rt2);
    let mut buf = [0u8; 16];
    buf[0..8].copy_from_slice(&v1.to_le_bytes());
    buf[8..16].copy_from_slice(&v2.to_le_bytes());

    let old_tag = ctx.mmu.get_granule_tag(Address::new(sp, untagged));
    ctx.mmu
        .set_granule_tag(Address::new(sp, untagged), MTE_GRANULE_SIZE, tag);
    let tagged = Address::new(sp, mte_tag_ptr(untagged, tag));
    if let Err(fault) = ctx.mmu.write_bytes(tagged, &buf) {
        ctx.mmu
            .set_granule_tag(Address::new(sp, untagged), MTE_GRANULE_SIZE, old_tag);
        return Err(fault.into_emu_exit());
    }
    if mode == 1 || mode == 3 {
        write_x_or_sp(ctx.cpu, ctx.isa, rn, wb_addr);
    }
    ctx.fidelity
        .record(MTE2_OP_NAME, ExecutionFidelity::Architectural);
    Ok(UserOpOutcome::Continue(None))
}

fn exec_mte_sysreg(
    user_op: UserOpId,
    word: u32,
    rt: usize,
    ctx: &mut UserOpContext<'_>,
) -> Result<UserOpOutcome, EmuExit> {
    let is_mrs = ((word >> 21) & 1) != 0;
    let key = ((word >> 5) & 0xffff) as u16;
    if is_mrs {
        let val = match key {
            SYSREG_GCR_EL1 => gcr_el1(ctx.cpu),
            SYSREG_RGSR_EL1 => rgsr_el1(ctx.cpu),
            SYSREG_TFSR_EL1 => tfsr_el1(ctx.cpu),
            SYSREG_TFSRE0_EL1 => tfsre0_el1(ctx.cpu),
            _ => {
                ctx.fidelity
                    .record(MTE2_OP_NAME, ExecutionFidelity::Unmodeled);
                return Err(EmuExit::UnmodeledOp {
                    user_op,
                    name: MTE2_OP_NAME.to_string(),
                    addr: ctx.addr,
                });
            }
        };
        write_x_or_discard(ctx.cpu, ctx.isa, rt, val);
    } else {
        let val = read_x_or_zero(ctx.cpu, ctx.isa, rt);
        match key {
            SYSREG_GCR_EL1 => {
                set_gcr_el1(ctx.cpu, val);
                if ctx.isa.registers.by_name("gcr_el1").is_some() {
                    let _ok = ctx
                        .cpu
                        .set_reg(ctx.isa, "gcr_el1", u128::from(val & 0x1_ffff));
                }
            }
            SYSREG_RGSR_EL1 => set_rgsr_el1(ctx.cpu, val),
            SYSREG_TFSR_EL1 => set_tfsr_el1(ctx.cpu, val),
            SYSREG_TFSRE0_EL1 => set_tfsre0_el1(ctx.cpu, val),
            _ => {
                ctx.fidelity
                    .record(MTE2_OP_NAME, ExecutionFidelity::Unmodeled);
                return Err(EmuExit::UnmodeledOp {
                    user_op,
                    name: MTE2_OP_NAME.to_string(),
                    addr: ctx.addr,
                });
            }
        }
    }
    ctx.fidelity
        .record(MTE2_OP_NAME, ExecutionFidelity::Architectural);
    Ok(UserOpOutcome::Continue(None))
}

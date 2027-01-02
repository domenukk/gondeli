// SPDX-License-Identifier: MIT OR Apache-2.0
//! Architectural x86-64 AVX-512 (EVEX `ZMM0..31` + `k0..k7` opmasks, AVX-512F/BW/DQ/VL/CD/VPOPCNTDQ)
//! `CALLOTHER` execution handler (`x86_avx512_exec`).
//!
//! Synchronizes `ZMM0..31` directly with architectural `ZMM`/`YMM`/`XMM` registers in [`CpuState`]
//! (falling back to snapshotable `reg_file` extra space if absent in a custom ISA) and keeps
//! AVX-512 CPUID feature bits OFF by default unless explicitly opted in.

use gndli_core::{Address, AddressSpaceId};
use gndli_sleigh::{ExecutionFidelity, IsaInfo, UserOpId};
use rustc_apfloat::ieee::{Double, Single};
use rustc_apfloat::{Float, Round};

use crate::error::EmuExit;
use crate::overlay_handlers::{UserOpContext, UserOpOutcome};
use crate::state::{CpuState, RoundingMode};
use crate::value::Value;

const AVX512_OP_NAME: &str = "x86_avx512_exec";

/// Private snapshotable storage inside `CpuState::reg_file` for fallback `ZMM0..31`, `k0..k7`,
/// and the opt-in AVX-512 CPUID flag.
const AVX512_STATE_SPACE: AddressSpaceId = AddressSpaceId(0xff51);
const OFF_FALLBACK_ZMM: u64 = 0;
const OFF_FALLBACK_K: u64 = 32 * 64;
const OFF_CPUID_OPT_IN: u64 = OFF_FALLBACK_K + 8 * 8;

const KIND_VEX_KMASK: u8 = 1;
const FLAG_HAS_MEM: u8 = 1 << 0;
const FLAG_DISP8_COMPRESSED: u8 = 1 << 2;
const FLAG_HAS_FS: u8 = 1 << 3;
const FLAG_HAS_GS: u8 = 1 << 4;

const ZMM_NAMES: [&str; 32] = [
    "ZMM0", "ZMM1", "ZMM2", "ZMM3", "ZMM4", "ZMM5", "ZMM6", "ZMM7", "ZMM8", "ZMM9", "ZMM10",
    "ZMM11", "ZMM12", "ZMM13", "ZMM14", "ZMM15", "ZMM16", "ZMM17", "ZMM18", "ZMM19", "ZMM20",
    "ZMM21", "ZMM22", "ZMM23", "ZMM24", "ZMM25", "ZMM26", "ZMM27", "ZMM28", "ZMM29", "ZMM30",
    "ZMM31",
];

const YMM_NAMES: [&str; 16] = [
    "YMM0", "YMM1", "YMM2", "YMM3", "YMM4", "YMM5", "YMM6", "YMM7", "YMM8", "YMM9", "YMM10",
    "YMM11", "YMM12", "YMM13", "YMM14", "YMM15",
];

const XMM_NAMES: [&str; 16] = [
    "XMM0", "XMM1", "XMM2", "XMM3", "XMM4", "XMM5", "XMM6", "XMM7", "XMM8", "XMM9", "XMM10",
    "XMM11", "XMM12", "XMM13", "XMM14", "XMM15",
];

const K_NAMES: [&str; 8] = ["K0", "K1", "K2", "K3", "K4", "K5", "K6", "K7"];

const GPR64_NAMES: [&str; 16] = [
    "RAX", "RCX", "RDX", "RBX", "RSP", "RBP", "RSI", "RDI", "R8", "R9", "R10", "R11", "R12", "R13",
    "R14", "R15",
];

/// Returns `true` when AVX-512 CPUID feature advertisement has been explicitly enabled on `cpu`.
///
/// Defaults to `false` so host glibc IFUNCs stay on x86-64-v3 paths.
#[must_use]
pub fn cpuid_avx512_enabled(cpu: &CpuState) -> bool {
    let mut b = [0u8; 1];
    cpu.reg_file
        .read_raw(AVX512_STATE_SPACE, OFF_CPUID_OPT_IN, &mut b);
    b[0] != 0
}

/// Enable or disable opt-in AVX-512 CPUID feature bits on `cpu` (default `false`).
// PUBLIC-SDK: Opt-in AVX-512 CPUID feature advertisement control for embedders and tests.
pub fn set_cpuid_avx512_enabled(cpu: &mut CpuState, enabled: bool) {
    cpu.reg_file
        .write_raw(AVX512_STATE_SPACE, OFF_CPUID_OPT_IN, &[u8::from(enabled)]);
}

/// Read full 512-bit `ZMM[idx]` (`0..32`), synchronizing with `ZMM`/`YMM`/`XMM` in `cpu`.
#[must_use]
pub fn read_zmm(cpu: &CpuState, isa: &IsaInfo, idx: usize) -> [u8; 64] {
    let i = idx & 31;
    let mut out = [0u8; 64];
    if let Some(vn) = isa.registers.varnode_by_name(ZMM_NAMES[i])
        && vn.size == 64
        && let Ok(val) = cpu.read_varnode(vn)
    {
        out.copy_from_slice(&val.as_le_bytes()[..64]);
        return out;
    }
    cpu.reg_file.read_raw(
        AVX512_STATE_SPACE,
        OFF_FALLBACK_ZMM + (i as u64) * 64,
        &mut out,
    );
    if i < 16 {
        if let Some(vn) = isa.registers.varnode_by_name(YMM_NAMES[i])
            && let Ok(val) = cpu.read_varnode(vn)
        {
            let n = val.len().min(32);
            out[..n].copy_from_slice(&val.as_le_bytes()[..n]);
        } else if let Some(vn) = isa.registers.varnode_by_name(XMM_NAMES[i])
            && let Ok(val) = cpu.read_varnode(vn)
        {
            let n = val.len().min(16);
            out[..n].copy_from_slice(&val.as_le_bytes()[..n]);
        }
    }
    out
}

/// Write full 512-bit `ZMM[idx]` (`0..32`), synchronizing `YMM`/`XMM` aliases in `cpu`.
pub fn write_zmm(cpu: &mut CpuState, isa: &IsaInfo, idx: usize, bytes: &[u8; 64]) {
    let i = idx & 31;
    if let Some(vn) = isa.registers.varnode_by_name(ZMM_NAMES[i])
        && vn.size == 64
        && let Ok(val) = Value::from_le_bytes(bytes)
    {
        let _ok = cpu.write_varnode(vn, &val);
        return;
    }
    cpu.reg_file.write_raw(
        AVX512_STATE_SPACE,
        OFF_FALLBACK_ZMM + (i as u64) * 64,
        bytes,
    );
    if i < 16 {
        if let Some(vn) = isa.registers.varnode_by_name(YMM_NAMES[i])
            && vn.size <= 32
            && let Ok(val) = Value::from_le_bytes(&bytes[..vn.size as usize])
        {
            let _ok = cpu.write_varnode(vn, &val);
        } else if let Some(vn) = isa.registers.varnode_by_name(XMM_NAMES[i])
            && vn.size <= 16
            && let Ok(val) = Value::from_le_bytes(&bytes[..vn.size as usize])
        {
            let _ok = cpu.write_varnode(vn, &val);
        }
    }
}

/// Read 64-bit opmask register `k0..k7`.
#[must_use]
pub fn read_k(cpu: &CpuState, isa: &IsaInfo, idx: usize) -> u64 {
    let i = idx & 7;
    if let Some(vn) = isa.registers.varnode_by_name(K_NAMES[i])
        && let Ok(val) = cpu.read_varnode(vn)
    {
        return val.as_u64();
    }
    let mut b = [0u8; 8];
    cpu.reg_file
        .read_raw(AVX512_STATE_SPACE, OFF_FALLBACK_K + (i as u64) * 8, &mut b);
    u64::from_le_bytes(b)
}

/// Write 64-bit opmask register `k0..k7`.
pub fn write_k(cpu: &mut CpuState, isa: &IsaInfo, idx: usize, val: u64) {
    let i = idx & 7;
    if let Some(vn) = isa.registers.varnode_by_name(K_NAMES[i]) {
        let sz = (vn.size as u8).clamp(1, 8);
        let _ok = cpu.write_varnode(vn, &Value::from_u64(val, sz));
        return;
    }
    cpu.reg_file.write_raw(
        AVX512_STATE_SPACE,
        OFF_FALLBACK_K + (i as u64) * 8,
        &val.to_le_bytes(),
    );
}

pub(super) fn read_gpr(cpu: &CpuState, isa: &IsaInfo, idx: usize) -> u64 {
    cpu.get_reg(isa, GPR64_NAMES[idx & 15]).unwrap_or(0) as u64
}

fn write_gpr(cpu: &mut CpuState, isa: &IsaInfo, idx: usize, val: u64) {
    let _ok = cpu.set_reg(isa, GPR64_NAMES[idx & 15], u128::from(val));
}

#[derive(Clone, Copy)]
pub(super) struct EvexInfo {
    pub(super) mm: u8,
    pub(super) w: bool,
    pub(super) pp: u8,
    pub(super) opcode: u8,
    pub(super) modrm: u8,
    pub(super) imm8: u8,
    pub(super) flags: u8,
    pub(super) reg: usize,
    pub(super) nds: usize,
    pub(super) rm_vec: usize,
    pub(super) rm_gpr: usize,
    pub(super) aaa: usize,
    pub(super) zeroing: bool,
    pub(super) b_bit: bool,
    pub(super) ll: u8,
    pub(super) vl: usize,
    pub(super) ea_base: u64,
    pub(super) disp8_sext: i64,
}

impl EvexInfo {
    fn from_args(args: &[Value]) -> (u8, Self) {
        let meta = args.first().map_or(0, Value::as_u64);
        let ea_base = args.get(1).map_or(0, Value::as_u64);
        let disp8_sext = args.get(2).map_or(0, Value::as_u64) as i64;
        let kind = (meta & 0xff) as u8;
        let p0 = ((meta >> 8) & 0xff) as u8;
        let p1 = ((meta >> 16) & 0xff) as u8;
        let p2 = ((meta >> 24) & 0xff) as u8;
        let opcode = ((meta >> 32) & 0xff) as u8;
        let modrm = ((meta >> 40) & 0xff) as u8;
        let imm8 = ((meta >> 48) & 0xff) as u8;
        let flags = ((meta >> 56) & 0xff) as u8;

        let r = (((p0 >> 7) & 1) ^ 1) as usize;
        let x = (((p0 >> 6) & 1) ^ 1) as usize;
        let b = (((p0 >> 5) & 1) ^ 1) as usize;
        let rp = (((p0 >> 4) & 1) ^ 1) as usize;
        let vp = (((p2 >> 3) & 1) ^ 1) as usize;
        let vvvv = ((!p1 >> 3) & 0x0f) as usize;
        let has_mem = (flags & FLAG_HAS_MEM) != 0;
        let b_bit = (p2 & 0x10) != 0;
        let ll = (p2 >> 5) & 3;
        let vl = if !has_mem && b_bit {
            64
        } else {
            match ll {
                0 => 16,
                1 => 32,
                _ => 64,
            }
        };
        let info = Self {
            mm: p0 & 3,
            w: (p1 & 0x80) != 0,
            pp: p1 & 3,
            opcode,
            modrm,
            imm8,
            flags,
            reg: (rp << 4) | (r << 3) | usize::from((modrm >> 3) & 7),
            nds: (vp << 4) | vvvv,
            rm_vec: (x << 4) | (b << 3) | usize::from(modrm & 7),
            rm_gpr: (b << 3) | usize::from(modrm & 7),
            aaa: usize::from(p2 & 7),
            zeroing: (p2 & 0x80) != 0,
            b_bit,
            ll,
            vl,
            ea_base,
            disp8_sext,
        };
        (kind, info)
    }

    #[inline]
    pub(super) const fn has_mem(self) -> bool {
        (self.flags & FLAG_HAS_MEM) != 0
    }

    #[inline]
    pub(super) fn eff_addr(self, cpu: &CpuState, disp8_n: usize) -> u64 {
        let mut ea = self.ea_base;
        if (self.flags & FLAG_DISP8_COMPRESSED) != 0 {
            ea = ea.wrapping_add(self.disp8_sext.wrapping_mul(disp8_n as i64) as u64);
        }
        if (self.flags & FLAG_HAS_FS) != 0 {
            ea = ea.wrapping_add(cpu.seg_bases.fs_base);
        }
        if (self.flags & FLAG_HAS_GS) != 0 {
            ea = ea.wrapping_add(cpu.seg_bases.gs_base);
        }
        ea
    }

    #[inline]
    pub(super) fn write_mask(self, cpu: &CpuState, isa: &IsaInfo) -> u64 {
        if self.aaa == 0 {
            u64::MAX
        } else {
            read_k(cpu, isa, self.aaa)
        }
    }
}

/// Dispatch one `x86_avx512_exec` userop (EVEX or VEX opmask).
pub(crate) fn handle_avx512(
    user_op: UserOpId,
    args: &[Value],
    ctx: &mut UserOpContext<'_>,
) -> Result<UserOpOutcome, EmuExit> {
    let (kind, ev) = EvexInfo::from_args(args);
    let handled = if kind == KIND_VEX_KMASK {
        exec_vex_kmask(ev, ctx)?
    } else {
        match ev.mm {
            1 => super::avx512_0f::exec_evex_0f(ev, ctx)?,
            2 => super::avx512_ext::exec_evex_0f38(ev, ctx)?,
            3 => super::avx512_ext::exec_evex_0f3a(ev, ctx)?,
            _ => false,
        }
    };
    if handled {
        ctx.fidelity
            .record(AVX512_OP_NAME, ExecutionFidelity::Architectural);
        Ok(UserOpOutcome::Continue(None))
    } else {
        ctx.fidelity
            .record(AVX512_OP_NAME, ExecutionFidelity::Unmodeled);
        Err(EmuExit::UnmodeledOp {
            user_op,
            name: format!(
                "{AVX512_OP_NAME}(kind={kind},mm={},pp={},w={},op={:#04x})",
                ev.mm,
                ev.pp,
                u8::from(ev.w),
                ev.opcode
            ),
            addr: ctx.addr,
        })
    }
}

pub(super) fn read_src_vec(
    ev: EvexInfo,
    elem_bytes: usize,
    allow_bcast: bool,
    ctx: &mut UserOpContext<'_>,
) -> Result<[u8; 64], EmuExit> {
    if !ev.has_mem() {
        return Ok(read_zmm(ctx.cpu, ctx.isa, ev.rm_vec));
    }
    let sp = ctx.isa.default_space;
    let mut out = [0u8; 64];
    if allow_bcast && ev.b_bit {
        let ea = ev.eff_addr(ctx.cpu, elem_bytes);
        let mut scalar = [0u8; 8];
        ctx.mmu
            .read_bytes(Address::new(sp, ea), &mut scalar[..elem_bytes])
            .map_err(|f| f.into_emu_exit())?;
        for off in (0..ev.vl).step_by(elem_bytes) {
            out[off..off + elem_bytes].copy_from_slice(&scalar[..elem_bytes]);
        }
    } else {
        let ea = ev.eff_addr(ctx.cpu, ev.vl);
        ctx.mmu
            .read_bytes(Address::new(sp, ea), &mut out[..ev.vl])
            .map_err(|f| f.into_emu_exit())?;
    }
    Ok(out)
}

pub(super) fn read_src_half(
    ev: EvexInfo,
    elem_bytes: usize,
    allow_bcast: bool,
    ctx: &mut UserOpContext<'_>,
) -> Result<[u8; 64], EmuExit> {
    if !ev.has_mem() {
        return Ok(read_zmm(ctx.cpu, ctx.isa, ev.rm_vec));
    }
    let sp = ctx.isa.default_space;
    let half = ev.vl / 2;
    let mut out = [0u8; 64];
    if allow_bcast && ev.b_bit {
        let ea = ev.eff_addr(ctx.cpu, elem_bytes);
        let mut scalar = [0u8; 8];
        ctx.mmu
            .read_bytes(Address::new(sp, ea), &mut scalar[..elem_bytes])
            .map_err(|f| f.into_emu_exit())?;
        for off in (0..half).step_by(elem_bytes) {
            out[off..off + elem_bytes].copy_from_slice(&scalar[..elem_bytes]);
        }
    } else {
        let ea = ev.eff_addr(ctx.cpu, half);
        ctx.mmu
            .read_bytes(Address::new(sp, ea), &mut out[..half])
            .map_err(|f| f.into_emu_exit())?;
    }
    Ok(out)
}

pub(super) fn commit_zmm(
    dst: usize,
    vl: usize,
    elem: usize,
    ev: EvexInfo,
    computed: &[u8; 64],
    ctx: &mut UserOpContext<'_>,
) {
    let k = ev.write_mask(ctx.cpu, ctx.isa);
    let mut out = [0u8; 64];
    let old = if ev.aaa != 0 && !ev.zeroing {
        read_zmm(ctx.cpu, ctx.isa, dst)
    } else {
        [0u8; 64]
    };
    let lanes = vl / elem;
    for lane in 0..lanes {
        let off = lane * elem;
        if ((k >> lane) & 1) != 0 {
            out[off..off + elem].copy_from_slice(&computed[off..off + elem]);
        } else if !ev.zeroing {
            out[off..off + elem].copy_from_slice(&old[off..off + elem]);
        }
    }
    write_zmm(ctx.cpu, ctx.isa, dst, &out);
}

pub(super) fn store_masked_mem(
    ev: EvexInfo,
    elem: usize,
    src: &[u8; 64],
    ctx: &mut UserOpContext<'_>,
) -> Result<(), EmuExit> {
    let sp = ctx.isa.default_space;
    let ea = ev.eff_addr(ctx.cpu, ev.vl);
    if ev.aaa == 0 {
        ctx.mmu
            .write_bytes(Address::new(sp, ea), &src[..ev.vl])
            .map_err(|f| f.into_emu_exit())?;
        return Ok(());
    }
    let k = read_k(ctx.cpu, ctx.isa, ev.aaa);
    let lanes = ev.vl / elem;
    for lane in 0..lanes {
        if ((k >> lane) & 1) != 0 {
            let off = lane * elem;
            ctx.mmu
                .write_bytes(
                    Address::new(sp, ea.wrapping_add(off as u64)),
                    &src[off..off + elem],
                )
                .map_err(|f| f.into_emu_exit())?;
        }
    }
    Ok(())
}

#[inline]
pub(super) fn get_u16(buf: &[u8; 64], lane: usize) -> u16 {
    let o = lane * 2;
    u16::from_le_bytes([buf[o], buf[o + 1]])
}

#[inline]
pub(super) fn put_u16(buf: &mut [u8; 64], lane: usize, v: u16) {
    let o = lane * 2;
    buf[o..o + 2].copy_from_slice(&v.to_le_bytes());
}

#[inline]
pub(super) fn get_u32(buf: &[u8; 64], lane: usize) -> u32 {
    let o = lane * 4;
    u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]])
}

#[inline]
pub(super) fn put_u32(buf: &mut [u8; 64], lane: usize, v: u32) {
    let o = lane * 4;
    buf[o..o + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline]
pub(super) fn get_u64(buf: &[u8; 64], lane: usize) -> u64 {
    let o = lane * 8;
    u64::from_le_bytes([
        buf[o],
        buf[o + 1],
        buf[o + 2],
        buf[o + 3],
        buf[o + 4],
        buf[o + 5],
        buf[o + 6],
        buf[o + 7],
    ])
}

#[inline]
pub(super) fn put_u64(buf: &mut [u8; 64], lane: usize, v: u64) {
    let o = lane * 8;
    buf[o..o + 8].copy_from_slice(&v.to_le_bytes());
}

pub(super) fn ap_round(ev: EvexInfo, rm: RoundingMode) -> Round {
    if !ev.has_mem() && ev.b_bit {
        return match ev.ll {
            0 => Round::NearestTiesToEven,
            1 => Round::TowardNegative,
            2 => Round::TowardPositive,
            _ => Round::TowardZero,
        };
    }
    match rm {
        RoundingMode::NearestTiesToEven => Round::NearestTiesToEven,
        RoundingMode::TowardNegative => Round::TowardNegative,
        RoundingMode::TowardPositive => Round::TowardPositive,
        RoundingMode::TowardZero => Round::TowardZero,
        RoundingMode::NearestTiesToAway => Round::NearestTiesToAway,
    }
}

#[inline]
pub(super) fn fma_f32(a: u32, b: u32, c: u32, round: Round) -> u32 {
    let fa = Single::from_bits(u128::from(a));
    let fb = Single::from_bits(u128::from(b));
    let fc = Single::from_bits(u128::from(c));
    fa.mul_add_r(fb, fc, round).value.to_bits() as u32
}

#[inline]
pub(super) fn fma_f64(a: u64, b: u64, c: u64, round: Round) -> u64 {
    let fa = Double::from_bits(u128::from(a));
    let fb = Double::from_bits(u128::from(b));
    let fc = Double::from_bits(u128::from(c));
    fa.mul_add_r(fb, fc, round).value.to_bits() as u64
}

fn exec_vex_kmask(ev: EvexInfo, ctx: &mut UserOpContext<'_>) -> Result<bool, EmuExit> {
    let k_dst = ev.reg & 7;
    let k_src1 = ev.nds & 7;
    let k_src2 = usize::from(ev.modrm & 7);
    let width_bits: u32 = match (ev.mm, ev.opcode, ev.w, ev.pp) {
        (3, 0x30 | 0x32, false, _) => 8,
        (3, 0x30 | 0x32, true, _) => 16,
        (3, 0x31 | 0x33, false, _) => 32,
        (3, 0x31 | 0x33, true, _) => 64,
        (1, 0x92 | 0x93, false, 3) => 32,
        (1, 0x92 | 0x93, true, 3) => 64,
        (_, _, false, 0) => 16,
        (_, _, false, 1) => 8,
        (_, _, true, 1) => 32,
        _ => 64,
    };
    let mask = if width_bits == 64 {
        u64::MAX
    } else {
        (1u64 << width_bits) - 1
    };
    let byte_len = (width_bits / 8) as usize;
    let sp = ctx.isa.default_space;

    match (ev.mm, ev.opcode) {
        // KMOV k, k/m
        (1, 0x90) => {
            let val = if ev.has_mem() {
                let ea = ev.eff_addr(ctx.cpu, byte_len);
                let mut b = [0u8; 8];
                ctx.mmu
                    .read_bytes(Address::new(sp, ea), &mut b[..byte_len])
                    .map_err(|f| f.into_emu_exit())?;
                u64::from_le_bytes(b) & mask
            } else {
                read_k(ctx.cpu, ctx.isa, k_src2) & mask
            };
            write_k(ctx.cpu, ctx.isa, k_dst, val);
            Ok(true)
        }
        // KMOV m, k
        (1, 0x91) if ev.has_mem() => {
            let ea = ev.eff_addr(ctx.cpu, byte_len);
            let val = read_k(ctx.cpu, ctx.isa, k_dst) & mask;
            ctx.mmu
                .write_bytes(Address::new(sp, ea), &val.to_le_bytes()[..byte_len])
                .map_err(|f| f.into_emu_exit())?;
            Ok(true)
        }
        // KMOV k, r32/r64
        (1, 0x92) if !ev.has_mem() => {
            let val = read_gpr(ctx.cpu, ctx.isa, ev.rm_gpr) & mask;
            write_k(ctx.cpu, ctx.isa, k_dst, val);
            Ok(true)
        }
        // KMOV r32/r64, k
        (1, 0x93) if !ev.has_mem() => {
            let gpr_dst = ev.reg & 15;
            let val = read_k(ctx.cpu, ctx.isa, k_src2) & mask;
            write_gpr(ctx.cpu, ctx.isa, gpr_dst, val);
            Ok(true)
        }
        // KAND / KANDN / KOR / KXNOR / KXOR / KADD
        (1, 0x41 | 0x42 | 0x45 | 0x46 | 0x47 | 0x4a) => {
            let a = read_k(ctx.cpu, ctx.isa, k_src1) & mask;
            let b = read_k(ctx.cpu, ctx.isa, k_src2) & mask;
            let res = match ev.opcode {
                0x41 => a & b,
                0x42 => (!a) & b,
                0x45 => a | b,
                0x46 => !(a ^ b),
                0x47 => a ^ b,
                _ => a.wrapping_add(b),
            } & mask;
            write_k(ctx.cpu, ctx.isa, k_dst, res);
            Ok(true)
        }
        // KNOT
        (1, 0x44) => {
            let a = read_k(ctx.cpu, ctx.isa, k_src2) & mask;
            write_k(ctx.cpu, ctx.isa, k_dst, (!a) & mask);
            Ok(true)
        }
        // KUNPCKBW (pp=1,w=0), KUNPCKWD (pp=0,w=0), KUNPCKDQ (pp=0,w=1)
        (1, 0x4b) => {
            let half = match (ev.pp, ev.w) {
                (1, false) => 8u32,
                (0, false) => 16u32,
                _ => 32u32,
            };
            let hmask = (1u64 << half) - 1;
            let hi = read_k(ctx.cpu, ctx.isa, k_src1) & hmask;
            let lo = read_k(ctx.cpu, ctx.isa, k_src2) & hmask;
            write_k(ctx.cpu, ctx.isa, k_dst, (hi << half) | lo);
            Ok(true)
        }
        // KORTEST / KTEST
        (1, 0x98 | 0x99) => {
            let a = read_k(ctx.cpu, ctx.isa, k_dst) & mask;
            let b = read_k(ctx.cpu, ctx.isa, k_src2) & mask;
            let (zf, cf) = if ev.opcode == 0x98 {
                ((a | b) == 0, (a | b) == mask)
            } else {
                ((a & b) == 0, ((!a) & b) == 0)
            };
            let _z = ctx.cpu.set_reg(ctx.isa, "ZF", u128::from(zf));
            let _c = ctx.cpu.set_reg(ctx.isa, "CF", u128::from(cf));
            let _o = ctx.cpu.set_reg(ctx.isa, "OF", 0);
            let _s = ctx.cpu.set_reg(ctx.isa, "SF", 0);
            let _p = ctx.cpu.set_reg(ctx.isa, "PF", 0);
            let _a = ctx.cpu.set_reg(ctx.isa, "AF", 0);
            Ok(true)
        }
        // KSHIFTR / KSHIFTL
        (3, 0x30..=0x33) => {
            let src = read_k(ctx.cpu, ctx.isa, k_src2) & mask;
            let count = u32::from(ev.imm8);
            let is_left = ev.opcode >= 0x32;
            let res = if count >= width_bits {
                0
            } else if is_left {
                (src << count) & mask
            } else {
                src >> count
            };
            write_k(ctx.cpu, ctx.isa, k_dst, res);
            Ok(true)
        }
        _ => Ok(false),
    }
}

// SPDX-License-Identifier: MIT OR Apache-2.0
//! Architectural RISC-V Vector (`RVV 1.0`, `VLEN = 128`, `VLENB = 16`, `Zvbb`) and vector-CSR
//! `CALLOTHER` execution handler (`riscv_rvv_exec`).
//!
//! Destination writes stage into a 512-byte shadow copy of `v0..v31` before commit so overlap,
//! mask writes targeting `v0`, widening/narrowing, and faulting loads stay atomic.

#![forbid(unsafe_code)]

use gndli_core::Address;
use gndli_sleigh::{ExecutionFidelity, UserOpId};

use crate::error::{EmuExit, MemAccessFault};
use crate::overlay_handlers::{UserOpContext, UserOpOutcome};
use crate::state::{RVV_NUM_REGS, RVV_VLENB, RvvState};
use crate::value::Value;

macro_rules! def_consts {
    ($ty:ty; $($name:ident = $val:expr),* $(,)?) => { $(const $name: $ty = $val;)* };
}

macro_rules! bitset64 {
    ($($bit:expr),* $(,)?) => { 0u64 $(| (1u64 << ($bit)))* };
}

macro_rules! for_range {
    ($lo:expr, $hi:expr, $i:ident => $($body:tt)*) => { for $i in $lo..$hi { $($body)* } };
}

macro_rules! for_active {
    ($ex:expr, $i:ident => $($body:tt)*) => {
        for $i in $ex.vstart..$ex.vl {
            if $ex.active($i) { $($body)* }
        }
    };
}

macro_rules! fbin_op {
    ($f6:expr, $x:expr, $y:expr) => {
        match $f6 {
            F6_VFADD => $x + $y,
            F6_VFSUB => $x - $y,
            F6_VFRSUB => $y - $x,
            F6_VFMUL => $x * $y,
            F6_VFDIV => $x / $y,
            _ => $y / $x,
        }
    };
}

const RVV_USER_OP_NAME: &str = "riscv_rvv_exec";
const SCALAR_OUT_LEN: u8 = 8;

def_consts! { usize;
    BYTE_BITS = 8, VLEN_BITS = RVV_VLENB * 8, REG_MASK_US = RVV_NUM_REGS - 1,
    LMUL_UNIT_8 = 8, HALF_B = 2, WORD_B = 4, DWORD_B = 8, MAX_SEG = 8, MAX_LMUL = 8,
    LUMOP_UNIT = 0x00, LUMOP_WHOLE = 0x08, LUMOP_MASK = 0x0b, LUMOP_FF = 0x10,
    RS1_VMV_XS = 0x00, RS1_VCPOP_M = 0x10, RS1_VFIRST_M = 0x11,
    RS1_VZEXT_VF8 = 0x02, RS1_VSEXT_VF8 = 0x03, RS1_VZEXT_VF4 = 0x04, RS1_VSEXT_VF4 = 0x05,
    RS1_VZEXT_VF2 = 0x06, RS1_VSEXT_VF2 = 0x07, RS1_VBREV8 = 0x08, RS1_VREV8 = 0x09,
    RS1_VBREV = 0x0a, RS1_VCLZ = 0x0c, RS1_VCTZ = 0x0d, RS1_VCPOP_V = 0x0e,
    RS1_VMSBF = 0x01, RS1_VMSOF = 0x02, RS1_VMSIF = 0x03, RS1_VIOTA = 0x10, RS1_VID = 0x11,
    RS1_FCVT_XUF = 0x00, RS1_FCVT_XF = 0x01, RS1_FCVT_FXU = 0x02, RS1_FCVT_FX = 0x03,
    RS1_FCVT_RTZ_XUF = 0x06, RS1_FCVT_RTZ_XF = 0x07,
}

def_consts! { u64;
    VILL_BIT = 1u64 << 63, VLMUL_MASK = 0x7, VSEW_MASK = 0x7,
    VXSAT_MASK = 0x1, VXRM_MASK = 0x3, VSTART_MASK = (VLEN_BITS as u64) - 1,
    NANBOX_HI = 0xffff_ffff_0000_0000, CANON_F64_NAN = 0x7ff8_0000_0000_0000,
    LOW32_MASK = 0xffff_ffff, NOT_FOUND = u64::MAX,
}

def_consts! { u32;
    VSEW_SH = 3, VTYPE_RES_SH = 8, VXRM_VCSR_SH = 1, CANON_F32_NAN = 0x7fc0_0000,
    OPC_LOAD_FP = 0x07, OPC_STORE_FP = 0x27, OPC_OP_V = 0x57, OPC_SYSTEM = 0x73,
    OPC_MASK = 0x7f, REG_MASK = 0x1f, F3_MASK = 0x07, MOP_MASK = 0x03,
    CSR_MASK = 0xfff, ZIMM11_MASK = 0x7ff, ZIMM10_MASK = 0x3ff,
    RD_SH = 7, F3_SH = 12, RS1_SH = 15, RS2_SH = 20, VM_SH = 25, F7_SH = 25,
    F6_SH = 26, MOP_SH = 26, MEW_SH = 28, NF_SH = 29, TOP2_SH = 30, TOP1_SH = 31,
    F3_OPIVV = 0, F3_OPFVV = 1, F3_OPMVV = 2, F3_OPIVI = 3,
    F3_OPIVX = 4, F3_OPFVF = 5, F3_OPMVX = 6, F3_OPCFG = 7,
    TOP2_VSETIVLI = 3, F7_VSETVL = 0x40,
    MOP_UNIT = 0, MOP_IDX_U = 1, MOP_STRIDED = 2, MOP_IDX_O = 3,
    CSR_VSTART = 0x008, CSR_VXSAT = 0x009, CSR_VXRM = 0x00a, CSR_VCSR = 0x00f,
    CSR_VL = 0xc20, CSR_VTYPE = 0xc21, CSR_VLENB = 0xc22,
    CSR_OP_MASK = 0x3, CSR_RW = 1, CSR_RS = 2, CSR_RC = 3,
    F6_VADD = 0x00, F6_VANDN = 0x01, F6_VSUB = 0x02, F6_VRSUB = 0x03,
    F6_VMINU = 0x04, F6_VMIN = 0x05, F6_VMAXU = 0x06, F6_VMAX = 0x07,
    F6_VAND = 0x09, F6_VOR = 0x0a, F6_VXOR = 0x0b, F6_VRGATHER = 0x0c,
    F6_VSLIDEUP = 0x0e, F6_VSLIDEDOWN = 0x0f, F6_VADC = 0x10, F6_VMADC = 0x11,
    F6_VSBC = 0x12, F6_VMSBC = 0x13, F6_VROR = 0x14, F6_VROL = 0x15,
    F6_VMERGE = 0x17, F6_VMSEQ = 0x18, F6_VMSNE = 0x19, F6_VMSLTU = 0x1a,
    F6_VMSLT = 0x1b, F6_VMSLEU = 0x1c, F6_VMSLE = 0x1d, F6_VMSGTU = 0x1e, F6_VMSGT = 0x1f,
    F6_VSADDU = 0x20, F6_VSADD = 0x21, F6_VSSUBU = 0x22, F6_VSSUB = 0x23,
    F6_VSLL = 0x25, F6_VMVNR = 0x27, F6_VSRL = 0x28, F6_VSRA = 0x29,
    F6_VNSRL = 0x2c, F6_VNSRA = 0x2d, F6_VWSLL = 0x35,
    F6_VREDSUM = 0x00, F6_VREDAND = 0x01, F6_VREDOR = 0x02, F6_VREDXOR = 0x03,
    F6_VREDMINU = 0x04, F6_VREDMIN = 0x05, F6_VREDMAXU = 0x06, F6_VREDMAX = 0x07,
    F6_VAADDU = 0x08, F6_VAADD = 0x09, F6_VASUBU = 0x0a, F6_VASUB = 0x0b,
    F6_VSLIDE1UP = 0x0e, F6_VSLIDE1DOWN = 0x0f, F6_VWXUNARY0 = 0x10, F6_VXUNARY0 = 0x12,
    F6_VMUNARY0 = 0x14, F6_VCOMPRESS = 0x17, F6_VMANDN = 0x18, F6_VMAND = 0x19,
    F6_VMOR = 0x1a, F6_VMXOR = 0x1b, F6_VMORN = 0x1c, F6_VMNAND = 0x1d,
    F6_VMNOR = 0x1e, F6_VMXNOR = 0x1f, F6_VDIVU = 0x20, F6_VDIV = 0x21,
    F6_VREMU = 0x22, F6_VREM = 0x23, F6_VMULHU = 0x24, F6_VMUL = 0x25,
    F6_VMULHSU = 0x26, F6_VMULH = 0x27, F6_VMADD = 0x29, F6_VNMSUB = 0x2b,
    F6_VMACC = 0x2d, F6_VNMSAC = 0x2f, F6_VWADDU = 0x30, F6_VWADD = 0x31,
    F6_VWSUBU = 0x32, F6_VWSUB = 0x33, F6_VWADDUW = 0x34, F6_VWADDW = 0x35,
    F6_VWSUBUW = 0x36, F6_VWSUBW = 0x37, F6_VWMULU = 0x38, F6_VWMULSU = 0x3a, F6_VWMUL = 0x3b,
    F6_VFADD = 0x00, F6_VFSUB = 0x02, F6_VFMV_FS = 0x10, F6_VFUNARY0 = 0x12,
    F6_VFMV_VF = 0x17, F6_VFDIV = 0x20, F6_VFRDIV = 0x21, F6_VFMUL = 0x24, F6_VFRSUB = 0x27,
}

const UIMM_F6: u64 = bitset64! {
    F6_VRGATHER, F6_VSLIDEUP, F6_VSLIDEDOWN, F6_VROR, F6_VROL, F6_VSLL, F6_VSRL, F6_VSRA,
    F6_VNSRL, F6_VNSRA, F6_VWSLL
};
const OPI_ALU_F6: u64 = bitset64! {
    F6_VADD, F6_VANDN, F6_VSUB, F6_VRSUB, F6_VMINU, F6_VMIN, F6_VMAXU, F6_VMAX, F6_VAND,
    F6_VOR, F6_VXOR, F6_VSADDU, F6_VSADD, F6_VSSUBU, F6_VSSUB, F6_VSLL, F6_VSRL, F6_VSRA,
    F6_VROR, F6_VROL
};
const OPI_NO_VI_F6: u64 = bitset64! {
    F6_VANDN, F6_VSUB, F6_VMINU, F6_VMIN, F6_VMAXU, F6_VMAX, F6_VSSUBU, F6_VSSUB
};
const OPM_ALU_F6: u64 = bitset64! {
    F6_VAADDU, F6_VAADD, F6_VASUBU, F6_VASUB, F6_VDIVU, F6_VDIV, F6_VREMU, F6_VREM,
    F6_VMULHU, F6_VMUL, F6_VMULHSU, F6_VMULH, F6_VMADD, F6_VNMSUB, F6_VMACC, F6_VNMSAC
};
const OPF_BIN_F6: u64 = bitset64! {
    F6_VFADD, F6_VFSUB, F6_VFRSUB, F6_VFMUL, F6_VFDIV, F6_VFRDIV
};
const ZVBB_UN_RS1: u64 = bitset64! {
    RS1_VBREV8, RS1_VREV8, RS1_VBREV, RS1_VCLZ, RS1_VCTZ, RS1_VCPOP_V
};
const LMUL_TABLE: [usize; 8] = [8, 16, 32, 64, 0, 1, 2, 4];
const EEW_LUT: [usize; 8] = [1, 0, 0, 0, 0, 2, 4, 8];

type VecBank = [[u8; RVV_VLENB]; RVV_NUM_REGS];
type OpResult = Option<Option<u64>>;
type MemResult = Result<OpResult, EmuExit>;

#[derive(Clone, Copy)]
struct Insn {
    raw: u32,
    opc: u32,
    vd: usize,
    f3: u32,
    rs1: usize,
    vs2: usize,
    vm: bool,
    f6: u32,
    rs1_val: u64,
    rs2_val: u64,
}

#[derive(Clone, Copy)]
struct VType {
    sew: usize,
    lmul_8: usize,
    vlmax: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Form {
    Vv,
    Vx,
    Vi,
}

struct Exec {
    insn: Insn,
    vt: VType,
    vstart: usize,
    vl: usize,
    cur: VecBank,
    next: VecBank,
}

const fn has(mask: u64, bit: u32) -> bool {
    ((mask >> bit) & 1) != 0
}

fn pick<T>(cond: bool, t: T, f: T) -> T {
    if cond { t } else { f }
}

const fn emask(sew: usize) -> u64 {
    u64::MAX >> (64 - sew * BYTE_BITS)
}

const fn sext(v: u64, sew: usize) -> i64 {
    let s = (64 - sew * BYTE_BITS) as u32;
    ((v << s) as i64) >> s
}

const fn simm5(rs1: usize) -> u64 {
    ((((rs1 as i8) << 3) >> 3) as i64) as u64
}

const fn sh_mask(sew: usize) -> u32 {
    ((sew * BYTE_BITS) - 1) as u32
}

const fn whole_count(nf: usize) -> Option<usize> {
    let n = nf + 1;
    if n == 1 || n == 2 || n == 4 || n == 8 {
        Some(n)
    } else {
        None
    }
}

fn get_e(bank: &VecBank, base: usize, i: usize, sew: usize) -> u64 {
    let bo = i * sew;
    let b = &bank[(base + (bo / RVV_VLENB)) & REG_MASK_US];
    let o = bo & (RVV_VLENB - 1);
    let mut tmp = [0u8; DWORD_B];
    tmp[..sew].copy_from_slice(&b[o..o + sew]);
    u64::from_le_bytes(tmp)
}

fn set_e(bank: &mut VecBank, base: usize, i: usize, sew: usize, v: u64) {
    let bo = i * sew;
    let r = (base + (bo / RVV_VLENB)) & REG_MASK_US;
    let o = bo & (RVV_VLENB - 1);
    bank[r][o..o + sew].copy_from_slice(&v.to_le_bytes()[..sew]);
}

fn get_b(reg: &[u8; RVV_VLENB], i: usize) -> bool {
    let byte = i / BYTE_BITS;
    byte < RVV_VLENB && ((reg[byte] >> (i & (BYTE_BITS - 1))) & 1) != 0
}

fn set_b(reg: &mut [u8; RVV_VLENB], i: usize, v: bool) {
    let byte = i / BYTE_BITS;
    let sh = i & (BYTE_BITS - 1);
    if byte < RVV_VLENB {
        reg[byte] = (reg[byte] & !(1u8 << sh)) | (u8::from(v) << sh);
    }
}

impl Insn {
    const fn parse(raw: u32, rs1_val: u64, rs2_val: u64) -> Self {
        Self {
            raw,
            opc: raw & OPC_MASK,
            vd: ((raw >> RD_SH) & REG_MASK) as usize,
            f3: (raw >> F3_SH) & F3_MASK,
            rs1: ((raw >> RS1_SH) & REG_MASK) as usize,
            vs2: ((raw >> RS2_SH) & REG_MASK) as usize,
            vm: ((raw >> VM_SH) & 1) != 0,
            f6: raw >> F6_SH,
            rs1_val,
            rs2_val,
        }
    }
}

impl VType {
    const fn decode(vtype: u64) -> Option<Self> {
        let vsew = (vtype >> VSEW_SH) & VSEW_MASK;
        if (vtype & VILL_BIT) != 0 || (vtype >> VTYPE_RES_SH) != 0 || vsew > 3 {
            return None;
        }
        let sew = 1usize << vsew;
        let lmul_8 = LMUL_TABLE[(vtype & VLMUL_MASK) as usize];
        if sew > lmul_8 {
            return None;
        }
        Some(Self {
            sew,
            lmul_8,
            vlmax: (RVV_VLENB * lmul_8) / (sew * LMUL_UNIT_8),
        })
    }
}

impl Exec {
    fn active(&self, i: usize) -> bool {
        self.insn.vm || get_b(&self.cur[0], i)
    }
    fn s2(&self, i: usize) -> u64 {
        get_e(&self.cur, self.insn.vs2, i, self.vt.sew)
    }
    fn put(&mut self, i: usize, v: u64) {
        set_e(&mut self.next, self.insn.vd, i, self.vt.sew, v);
    }
    fn put_b(&mut self, i: usize, v: bool) {
        set_b(&mut self.next[self.insn.vd], i, v);
    }
    fn gather(&self, idx: u64) -> u64 {
        if idx < self.vt.vlmax as u64 {
            get_e(&self.cur, self.insn.vs2, idx as usize, self.vt.sew)
        } else {
            0
        }
    }
    fn s1(&self, i: usize, form: Form, imm: u64) -> u64 {
        match form {
            Form::Vv => get_e(&self.cur, self.insn.rs1, i, self.vt.sew),
            Form::Vx => self.insn.rs1_val,
            Form::Vi => imm,
        }
    }
}

/// Execute `riscv_rvv_exec(raw_word, rs1_val, rs2_val)` and return the optional scalar result.
pub(crate) fn try_handle_rvv_userop(
    args: &[Value],
    _out_len: u8,
    ctx: &mut UserOpContext<'_>,
) -> Result<Option<UserOpOutcome>, EmuExit> {
    let raw = args.first().map_or(0u32, |v| v.as_u64() as u32);
    let insn = Insn::parse(
        raw,
        args.get(1).map_or(0, Value::as_u64),
        args.get(2).map_or(0, Value::as_u64),
    );
    let res = match insn.opc {
        OPC_OP_V => exec_opv(insn, &mut ctx.cpu.rvv),
        OPC_LOAD_FP => exec_mem(true, insn, ctx)?,
        OPC_STORE_FP => exec_mem(false, insn, ctx)?,
        OPC_SYSTEM => exec_csr(insn, &mut ctx.cpu.rvv),
        _ => None,
    };
    let Some(scalar) = res else {
        ctx.fidelity
            .record(RVV_USER_OP_NAME, ExecutionFidelity::Unmodeled);
        let uid = ctx
            .isa
            .user_ops
            .iter()
            .position(|n| n == RVV_USER_OP_NAME)
            .map_or(0, |i| i as u32);
        return Err(EmuExit::UnmodeledOp {
            user_op: UserOpId(uid),
            name: format!("{RVV_USER_OP_NAME}({raw:#010x})"),
            addr: ctx.addr,
        });
    };
    ctx.fidelity
        .record(RVV_USER_OP_NAME, ExecutionFidelity::Architectural);
    Ok(Some(UserOpOutcome::Continue(
        scalar.map(|v| Value::from_u64(v, SCALAR_OUT_LEN)),
    )))
}

fn exec_csr(insn: Insn, rvv: &mut RvvState) -> OpResult {
    let csr = (insn.raw >> RS2_SH) & CSR_MASK;
    let op = insn.f3 & CSR_OP_MASK;
    let old = match csr {
        CSR_VSTART => rvv.vstart,
        CSR_VXSAT => u64::from(rvv.vxsat),
        CSR_VXRM => u64::from(rvv.vxrm),
        CSR_VCSR => (u64::from(rvv.vxrm) << VXRM_VCSR_SH) | u64::from(rvv.vxsat),
        CSR_VL => rvv.vl,
        CSR_VTYPE => rvv.vtype,
        CSR_VLENB => RVV_VLENB as u64,
        _ => return None,
    };
    if !matches!(op, CSR_RW | CSR_RS | CSR_RC) {
        return None;
    }
    if op == CSR_RW || insn.rs1 != 0 {
        let nv = match op {
            CSR_RW => insn.rs1_val,
            CSR_RS => old | insn.rs1_val,
            _ => old & !insn.rs1_val,
        };
        match csr {
            CSR_VSTART => rvv.vstart = nv & VSTART_MASK,
            CSR_VXSAT => rvv.vxsat = (nv & VXSAT_MASK) as u8,
            CSR_VXRM => rvv.vxrm = (nv & VXRM_MASK) as u8,
            CSR_VCSR => {
                rvv.vxsat = (nv & VXSAT_MASK) as u8;
                rvv.vxrm = ((nv >> VXRM_VCSR_SH) & VXRM_MASK) as u8;
            }
            _ => return None,
        }
    }
    Some((insn.vd != 0).then_some(old))
}

fn exec_vset(insn: Insn, rvv: &mut RvvState) -> OpResult {
    let is_imm = (insn.raw >> TOP2_SH) == TOP2_VSETIVLI;
    let raw_vt = if (insn.raw >> TOP1_SH) == 0 {
        u64::from((insn.raw >> RS2_SH) & ZIMM11_MASK)
    } else if is_imm {
        u64::from((insn.raw >> RS2_SH) & ZIMM10_MASK)
    } else if (insn.raw >> F7_SH) == F7_VSETVL {
        insn.rs2_val
    } else {
        return None;
    };
    let old_vt = VType::decode(rvv.vtype);
    rvv.vstart = 0;
    let Some(vt) = VType::decode(raw_vt) else {
        rvv.vtype = VILL_BIT;
        rvv.vl = 0;
        return Some((insn.vd != 0).then_some(0));
    };
    let vlmax = vt.vlmax as u64;
    let new_vl = if !is_imm && insn.rs1 == 0 {
        if insn.vd != 0 {
            vlmax
        } else if old_vt.is_some_and(|p| p.vlmax == vt.vlmax) {
            rvv.vl.min(vlmax)
        } else {
            rvv.vtype = VILL_BIT;
            rvv.vl = 0;
            return Some(None);
        }
    } else {
        insn.rs1_val.min(vlmax)
    };
    rvv.vtype = raw_vt;
    rvv.vl = new_vl;
    Some((insn.vd != 0).then_some(new_vl))
}

fn xfer(
    ctx: &mut UserOpContext<'_>,
    is_load: bool,
    off: u64,
    buf: &mut [u8],
) -> Result<(), EmuExit> {
    let addr = Address::new(ctx.isa.default_space, off);
    if is_load {
        ctx.mmu.read_bytes(addr, buf)
    } else {
        ctx.mmu.write_bytes(addr, buf)
    }
    .map_err(MemAccessFault::into_emu_exit)
}

fn exec_mem(is_load: bool, insn: Insn, ctx: &mut UserOpContext<'_>) -> MemResult {
    let eew = EEW_LUT[insn.f3 as usize];
    if eew == 0 || ((insn.raw >> MEW_SH) & 1) != 0 {
        return Ok(None);
    }
    let mop = (insn.raw >> MOP_SH) & MOP_MASK;
    let nf = ((insn.raw >> NF_SH) & F3_MASK) as usize;
    if mop == MOP_UNIT && insn.vs2 == LUMOP_WHOLE {
        let Some(nr) = whole_count(nf).filter(|_| insn.vm) else {
            return Ok(None);
        };
        let mut next = ctx.cpu.rvv.v;
        for r in 0..nr {
            let ri = (insn.vd + r) & REG_MASK_US;
            xfer(
                ctx,
                is_load,
                insn.rs1_val.wrapping_add((r * RVV_VLENB) as u64),
                &mut next[ri],
            )?;
        }
        ctx.cpu.rvv.v = next;
        ctx.cpu.rvv.vstart = 0;
        return Ok(Some(None));
    }
    if mop == MOP_UNIT && insn.vs2 == LUMOP_MASK {
        if !insn.vm || nf != 0 || eew != 1 {
            return Ok(None);
        }
        let evl = (ctx.cpu.rvv.vl as usize).div_ceil(BYTE_BITS).min(RVV_VLENB);
        let st = (ctx.cpu.rvv.vstart as usize).min(evl);
        if st < evl {
            let mut reg = ctx.cpu.rvv.v[insn.vd];
            xfer(
                ctx,
                is_load,
                insn.rs1_val.wrapping_add(st as u64),
                &mut reg[st..evl],
            )?;
            if is_load {
                ctx.cpu.rvv.v[insn.vd] = reg;
            }
        }
        ctx.cpu.rvv.vstart = 0;
        return Ok(Some(None));
    }
    let ff = match (mop, insn.vs2) {
        (MOP_UNIT, LUMOP_UNIT) => false,
        (MOP_UNIT, LUMOP_FF) if is_load => true,
        (MOP_UNIT, _) => return Ok(None),
        _ => false,
    };
    let Some(vt) = VType::decode(ctx.cpu.rvv.vtype) else {
        return Ok(None);
    };
    let nfields = nf + 1;
    let deew = pick(mop == MOP_IDX_U || mop == MOP_IDX_O, vt.sew, eew);
    let emul_8 = (deew * vt.lmul_8) / vt.sew;
    let rstride = emul_8.div_ceil(LMUL_UNIT_8).clamp(1, MAX_LMUL);
    if emul_8 == 0 || emul_8 > MAX_LMUL * LMUL_UNIT_8 || rstride * nfields > MAX_LMUL {
        return Ok(None);
    }
    let sp = ctx.isa.default_space;
    let vl = (ctx.cpu.rvv.vl as usize).min(vt.vlmax);
    let cur = ctx.cpu.rvv.v;
    let mut next = cur;
    let mut seg = [[0u8; DWORD_B]; MAX_SEG];
    for i in (ctx.cpu.rvv.vstart as usize)..vl {
        if !(insn.vm || get_b(&cur[0], i)) {
            continue;
        }
        let eb = match mop {
            MOP_UNIT => insn.rs1_val.wrapping_add((i * nfields * deew) as u64),
            MOP_STRIDED => insn
                .rs1_val
                .wrapping_add((i as u64).wrapping_mul(insn.rs2_val)),
            _ => insn.rs1_val.wrapping_add(get_e(&cur, insn.vs2, i, eew)),
        };
        if is_load {
            for (f, slot) in seg.iter_mut().enumerate().take(nfields) {
                let addr = Address::new(sp, eb.wrapping_add((f * deew) as u64));
                if let Err(err) = ctx.mmu.read_bytes(addr, &mut slot[..deew]) {
                    if ff && i > 0 {
                        ctx.cpu.rvv.v = next;
                        ctx.cpu.rvv.vl = i as u64;
                        ctx.cpu.rvv.vstart = 0;
                        return Ok(Some(None));
                    }
                    return Err(err.into_emu_exit());
                }
            }
            for (f, slot) in seg.iter().enumerate().take(nfields) {
                set_e(
                    &mut next,
                    insn.vd + f * rstride,
                    i,
                    deew,
                    u64::from_le_bytes(*slot),
                );
            }
        } else {
            for f in 0..nfields {
                let mut raw = get_e(&cur, insn.vd + f * rstride, i, deew).to_le_bytes();
                xfer(
                    ctx,
                    false,
                    eb.wrapping_add((f * deew) as u64),
                    &mut raw[..deew],
                )?;
            }
        }
    }
    if is_load {
        ctx.cpu.rvv.v = next;
    }
    ctx.cpu.rvv.vstart = 0;
    Ok(Some(None))
}

fn exec_opv(insn: Insn, rvv: &mut RvvState) -> OpResult {
    if insn.f3 == F3_OPCFG {
        return exec_vset(insn, rvv);
    }
    if insn.f3 == F3_OPIVI && insn.f6 == F6_VMVNR && insn.vm {
        let nr = whole_count(insn.rs1)?;
        let src = rvv.v;
        for r in 0..nr {
            rvv.v[(insn.vd + r) & REG_MASK_US] = src[(insn.vs2 + r) & REG_MASK_US];
        }
        rvv.vstart = 0;
        return Some(None);
    }
    let vt = VType::decode(rvv.vtype)?;
    let vstart = rvv.vstart as usize;
    let vl = (rvv.vl as usize).min(vt.vlmax);
    let mut ex = Exec {
        insn,
        vt,
        vstart,
        vl,
        cur: rvv.v,
        next: rvv.v,
    };
    let mut sat = false;
    let out = match insn.f3 {
        F3_OPIVV => exec_opi(&mut ex, Form::Vv, &mut sat)?,
        F3_OPIVX => exec_opi(&mut ex, Form::Vx, &mut sat)?,
        F3_OPIVI => exec_opi(&mut ex, Form::Vi, &mut sat)?,
        F3_OPMVV => exec_opm(&mut ex, Form::Vv, rvv.vxrm)?,
        F3_OPMVX => exec_opm(&mut ex, Form::Vx, rvv.vxrm)?,
        F3_OPFVV => exec_opf(&mut ex, Form::Vv)?,
        F3_OPFVF => exec_opf(&mut ex, Form::Vx)?,
        _ => return None,
    };
    rvv.v = ex.next;
    if sat {
        rvv.vxsat = 1;
    }
    rvv.vstart = 0;
    Some(out)
}

fn sat_s(res: i128, sew: usize, sat: &mut bool) -> u64 {
    let lim = 1i128 << ((sew * BYTE_BITS) as u32 - 1);
    if res < -lim {
        *sat = true;
        (-lim) as u64
    } else if res >= lim {
        *sat = true;
        (lim - 1) as u64
    } else {
        res as u64
    }
}

const fn round1(sum: i128, vxrm: u8) -> u64 {
    let inc = match vxrm & 3 {
        0 => sum & 1,
        1 => sum & 1 & (sum >> 1),
        2 => 0,
        _ => (!(sum >> 1)) & (sum & 1),
    };
    ((sum >> 1) + inc) as u64
}

fn exec_opi(ex: &mut Exec, form: Form, sat: &mut bool) -> OpResult {
    let sew = ex.vt.sew;
    let f6 = ex.insn.f6;
    let mask = emask(sew);
    let shm = sh_mask(sew);
    let imm = pick(has(UIMM_F6, f6), ex.insn.rs1 as u64, simm5(ex.insn.rs1));
    match f6 {
        F6_VNSRL | F6_VNSRA | F6_VWSLL => {
            let wide = sew * 2;
            if wide > DWORD_B {
                return None;
            }
            let wm = sh_mask(wide);
            for_active! { ex, i =>
                let sh = (ex.s1(i, form, imm) as u32) & wm;
                if f6 == F6_VWSLL { let v = ex.s2(i).wrapping_shl(sh); set_e(&mut ex.next, ex.insn.vd, i, wide, v); }
                else { let a = get_e(&ex.cur, ex.insn.vs2, i, wide); ex.put(i, pick(f6 == F6_VNSRL, a >> sh, (sext(a, wide) >> sh) as u64)); }
            }
            return Some(None);
        }
        F6_VRGATHER => {
            for_active! { ex, i => let v = ex.gather(ex.s1(i, form, imm)); ex.put(i, v); }
            return Some(None);
        }
        F6_VSLIDEUP if form == Form::Vv => {
            for_active! { ex, i => let v = ex.gather(get_e(&ex.cur, ex.insn.rs1, i, HALF_B)); ex.put(i, v); }
            return Some(None);
        }
        F6_VSLIDEUP | F6_VSLIDEDOWN if form != Form::Vv => {
            let off = ex.s1(0, form, imm) as usize;
            for_active! { ex, i =>
                if f6 == F6_VSLIDEUP { if i >= off { let v = ex.s2(i - off); ex.put(i, v); } }
                else { let v = ex.gather(i.saturating_add(off) as u64); ex.put(i, v); }
            }
            return Some(None);
        }
        F6_VMADC | F6_VMSBC if !(f6 == F6_VMSBC && form == Form::Vi) => {
            for_range! { ex.vstart, ex.vl, i =>
                let a = u128::from(ex.s2(i)); let b = u128::from(ex.s1(i, form, imm) & mask); let c = u128::from(!ex.insn.vm && get_b(&ex.cur[0], i));
                ex.put_b(i, pick(f6 == F6_VMADC, a + b + c > u128::from(mask), a < b + c));
            }
            return Some(None);
        }
        F6_VMSEQ..=F6_VMSGT => {
            let bad_lt = matches!(f6, F6_VMSLTU | F6_VMSLT) && form == Form::Vi;
            let bad_gt = matches!(f6, F6_VMSGTU | F6_VMSGT) && form == Form::Vv;
            if bad_lt || bad_gt {
                return None;
            }
            for_active! { ex, i =>
                let au = ex.s2(i); let bu = ex.s1(i, form, imm) & mask;
                let sa = sext(au, sew); let sb = sext(bu, sew);
                ex.put_b(i, match f6 {
                    F6_VMSEQ => au == bu, F6_VMSNE => au != bu, F6_VMSLTU => au < bu, F6_VMSLT => sa < sb,
                    F6_VMSLEU => au <= bu, F6_VMSLE => sa <= sb, F6_VMSGTU => au > bu, _ => sa > sb,
                });
            }
            return Some(None);
        }
        F6_VMERGE if !ex.insn.vm || ex.insn.vs2 == 0 => {
            for_range! { ex.vstart, ex.vl, i => let v = pick(ex.active(i), ex.s1(i, form, imm), ex.s2(i)); ex.put(i, v); }
            return Some(None);
        }
        F6_VADC | F6_VSBC if !ex.insn.vm && !(f6 == F6_VSBC && form == Form::Vi) => {
            for_range! { ex.vstart, ex.vl, i =>
                let a = ex.s2(i); let b = ex.s1(i, form, imm); let c = u64::from(get_b(&ex.cur[0], i));
                ex.put(i, pick(f6 == F6_VADC, a.wrapping_add(b).wrapping_add(c), a.wrapping_sub(b).wrapping_sub(c)));
            }
            return Some(None);
        }
        _ => {}
    }
    let bad = !has(OPI_ALU_F6, f6)
        || (f6 == F6_VRSUB && form == Form::Vv)
        || (form == Form::Vi && has(OPI_NO_VI_F6, f6));
    if bad {
        return None;
    }
    let ebits = (sew * BYTE_BITS) as u32;
    let ror_vi = (((f6 & 1) << 5) | (ex.insn.rs1 as u32)) & shm;
    for_active! { ex, i =>
        let au = ex.s2(i); let bu = ex.s1(i, form, imm) & mask;
        let sa = sext(au, sew); let sb = sext(bu, sew);
        let sh = (bu as u32) & shm;
        let r = match f6 {
            F6_VADD => au.wrapping_add(bu), F6_VANDN => au & !bu,
            F6_VSUB => au.wrapping_sub(bu), F6_VRSUB => bu.wrapping_sub(au),
            F6_VMINU => au.min(bu), F6_VMIN => sa.min(sb) as u64,
            F6_VMAXU => au.max(bu), F6_VMAX => sa.max(sb) as u64,
            F6_VAND => au & bu, F6_VOR => au | bu, F6_VXOR => au ^ bu,
            F6_VSADDU => { let s = u128::from(au) + u128::from(bu); if s > u128::from(mask) { *sat = true; mask } else { s as u64 } }
            F6_VSADD => sat_s(i128::from(sa) + i128::from(sb), sew, sat),
            F6_VSSUBU => if au < bu { *sat = true; 0 } else { au - bu },
            F6_VSSUB => sat_s(i128::from(sa) - i128::from(sb), sew, sat),
            F6_VSLL => au.wrapping_shl(sh), F6_VSRL => au >> sh, F6_VSRA => (sa >> sh) as u64,
            F6_VROR | F6_VROL if form == Form::Vi => (au >> ror_vi) | au.wrapping_shl(ebits.wrapping_sub(ror_vi) & shm),
            F6_VROR => (au >> sh) | au.wrapping_shl(ebits.wrapping_sub(sh) & shm),
            _ => au.wrapping_shl(sh) | (au >> (ebits.wrapping_sub(sh) & shm)),
        };
        ex.put(i, r);
    }
    Some(None)
}

fn exec_opm(ex: &mut Exec, form: Form, vxrm: u8) -> OpResult {
    let sew = ex.vt.sew;
    let f6 = ex.insn.f6;
    let mask = emask(sew);
    if form == Form::Vv && f6 <= F6_VREDMAX {
        if ex.vl == 0 {
            return Some(None);
        }
        let mut acc = get_e(&ex.cur, ex.insn.rs1, 0, sew);
        for_range! { 0, ex.vl, i => if ex.active(i) {
            let v = ex.s2(i);
            acc = match f6 {
                F6_VREDSUM => acc.wrapping_add(v), F6_VREDAND => acc & v, F6_VREDOR => acc | v, F6_VREDXOR => acc ^ v,
                F6_VREDMINU => acc.min(v), F6_VREDMAXU => acc.max(v),
                F6_VREDMIN => sext(acc, sew).min(sext(v, sew)) as u64, _ => sext(acc, sew).max(sext(v, sew)) as u64,
            } & mask;
        } }
        ex.put(0, acc);
        return Some(None);
    }
    match (form, f6) {
        (Form::Vv, F6_VWXUNARY0) => {
            let val = match ex.insn.rs1 {
                RS1_VMV_XS if ex.insn.vm => sext(ex.s2(0), sew) as u64,
                RS1_VCPOP_M => (0..ex.vl)
                    .filter(|&i| ex.active(i) && get_b(&ex.cur[ex.insn.vs2], i))
                    .count() as u64,
                RS1_VFIRST_M => (0..ex.vl)
                    .find(|&i| ex.active(i) && get_b(&ex.cur[ex.insn.vs2], i))
                    .map_or(NOT_FOUND, |i| i as u64),
                _ => return None,
            };
            return Some((ex.insn.vd != 0).then_some(val));
        }
        (Form::Vx, F6_VWXUNARY0) if ex.insn.vs2 == 0 && ex.insn.vm => {
            if ex.vl > 0 {
                ex.put(0, ex.insn.rs1_val);
            }
            return Some(None);
        }
        (Form::Vv, F6_VXUNARY0) => return exec_vxunary0(ex),
        (Form::Vv, F6_VMUNARY0) => return exec_vmunary0(ex),
        (Form::Vv, F6_VCOMPRESS) if ex.insn.vm => {
            let mut di = 0usize;
            for_range! { 0, ex.vl, i => if get_b(&ex.cur[ex.insn.rs1], i) { let v = ex.s2(i); ex.put(di, v); di += 1; } }
            return Some(None);
        }
        (Form::Vv, F6_VMANDN..=F6_VMXNOR) if ex.insn.vm => {
            for_range! { ex.vstart, ex.vl, i =>
                let a = get_b(&ex.cur[ex.insn.vs2], i); let b = get_b(&ex.cur[ex.insn.rs1], i);
                ex.put_b(i, match f6 {
                    F6_VMANDN => a && !b, F6_VMAND => a && b, F6_VMOR => a || b, F6_VMXOR => a ^ b,
                    F6_VMORN => a || !b, F6_VMNAND => !(a && b), F6_VMNOR => !(a || b), _ => !(a ^ b),
                });
            }
            return Some(None);
        }
        (Form::Vx, F6_VSLIDE1UP | F6_VSLIDE1DOWN) => {
            for_active! { ex, i =>
                let v = if f6 == F6_VSLIDE1UP { if i == 0 { ex.insn.rs1_val } else { ex.s2(i - 1) } }
                else if i + 1 < ex.vl { ex.s2(i + 1) } else { ex.insn.rs1_val };
                ex.put(i, v);
            }
            return Some(None);
        }
        _ => {}
    }
    if (F6_VWADDU..=F6_VWMUL).contains(&f6) {
        return exec_widen(ex, form);
    }
    if !has(OPM_ALU_F6, f6) {
        return None;
    }
    let ebits = (sew * BYTE_BITS) as u32;
    let smin = i64::MIN >> (64 - ebits);
    for_active! { ex, i =>
        let a2 = ex.s2(i); let a1 = ex.s1(i, form, 0) & mask;
        let ad = get_e(&ex.cur, ex.insn.vd, i, sew);
        let s2 = sext(a2, sew); let s1 = sext(a1, sew);
        let r = match f6 {
            F6_VAADDU => round1(i128::from(a2) + i128::from(a1), vxrm),
            F6_VAADD => round1(i128::from(s2) + i128::from(s1), vxrm),
            F6_VASUBU => round1(i128::from(a2) - i128::from(a1), vxrm),
            F6_VASUB => round1(i128::from(s2) - i128::from(s1), vxrm),
            F6_VDIVU => a2.checked_div(a1).unwrap_or(mask),
            F6_VDIV => if s1 == 0 { NOT_FOUND } else if s2 == smin && s1 == -1 { smin as u64 } else { (s2 / s1) as u64 },
            F6_VREMU => a2.checked_rem(a1).unwrap_or(a2),
            F6_VREM => if s1 == 0 { a2 } else if s2 == smin && s1 == -1 { 0 } else { (s2 % s1) as u64 },
            F6_VMULHU => ((u128::from(a2) * u128::from(a1)) >> ebits) as u64,
            F6_VMUL => a2.wrapping_mul(a1),
            F6_VMULHSU => ((i128::from(s2) * i128::from(a1)) >> ebits) as u64,
            F6_VMULH => ((i128::from(s2) * i128::from(s1)) >> ebits) as u64,
            F6_VMADD => a1.wrapping_mul(ad).wrapping_add(a2),
            F6_VNMSUB => a2.wrapping_sub(a1.wrapping_mul(ad)),
            F6_VMACC => a1.wrapping_mul(a2).wrapping_add(ad),
            _ => ad.wrapping_sub(a1.wrapping_mul(a2)),
        };
        ex.put(i, r);
    }
    Some(None)
}

fn exec_vxunary0(ex: &mut Exec) -> OpResult {
    let sew = ex.vt.sew;
    let rs1 = ex.insn.rs1;
    let div = match rs1 {
        RS1_VZEXT_VF2 | RS1_VSEXT_VF2 => 2,
        RS1_VZEXT_VF4 | RS1_VSEXT_VF4 => 4,
        RS1_VZEXT_VF8 | RS1_VSEXT_VF8 => 8,
        _ => 0,
    };
    if div != 0 {
        if sew < div {
            return None;
        }
        let nw = sew / div;
        for_active! { ex, i => let s = get_e(&ex.cur, ex.insn.vs2, i, nw); ex.put(i, pick((rs1 & 1) != 0, sext(s, nw) as u64, s)); }
        return Some(None);
    }
    if !has(ZVBB_UN_RS1, rs1 as u32) {
        return None;
    }
    let ebits = (sew * BYTE_BITS) as u32;
    for_active! { ex, i =>
        let v = ex.s2(i);
        let r = match rs1 {
            RS1_VBREV8 => { let mut b = v.to_le_bytes(); for x in &mut b[..sew] { *x = x.reverse_bits(); } u64::from_le_bytes(b) }
            RS1_VREV8 => { let mut b = v.to_le_bytes(); b[..sew].reverse(); u64::from_le_bytes(b) }
            RS1_VBREV => v.reverse_bits() >> (64 - ebits),
            RS1_VCLZ => u64::from(v.leading_zeros() - (64 - ebits)),
            RS1_VCTZ => u64::from(v.trailing_zeros().min(ebits)),
            _ => u64::from(v.count_ones()),
        };
        ex.put(i, r);
    }
    Some(None)
}

fn exec_vmunary0(ex: &mut Exec) -> OpResult {
    let rs1 = ex.insn.rs1;
    if matches!(rs1, RS1_VMSBF | RS1_VMSOF | RS1_VMSIF) {
        let mut seen = false;
        for_range! { 0, ex.vl, i => if ex.active(i) {
            let b = get_b(&ex.cur[ex.insn.vs2], i);
            ex.put_b(i, match rs1 { RS1_VMSBF => !seen && !b, RS1_VMSOF => !seen && b, _ => !seen });
            seen |= b;
        } }
    } else if rs1 == RS1_VIOTA {
        let mut sum = 0u64;
        for_range! { 0, ex.vl, i => if ex.active(i) { ex.put(i, sum); sum = sum.wrapping_add(u64::from(get_b(&ex.cur[ex.insn.vs2], i))); } }
    } else if rs1 == RS1_VID && ex.insn.vs2 == 0 {
        for_range! { 0, ex.vl, i => if ex.active(i) { ex.put(i, i as u64); } }
    } else {
        return None;
    }
    Some(None)
}

fn exec_widen(ex: &mut Exec, form: Form) -> OpResult {
    let sew = ex.vt.sew;
    let wide = sew * 2;
    let f6 = ex.insn.f6;
    if wide > DWORD_B || !matches!(f6, F6_VWADDU..=F6_VWMULU | F6_VWMULSU | F6_VWMUL) {
        return None;
    }
    let mask = emask(sew);
    for_active! { ex, i =>
        let a1 = ex.s1(i, form, 0) & mask; let a2 = ex.s2(i); let w2 = get_e(&ex.cur, ex.insn.vs2, i, wide);
        let r = match f6 {
            F6_VWADDU => a2.wrapping_add(a1), F6_VWSUBU => a2.wrapping_sub(a1),
            F6_VWADD => sext(a2, sew).wrapping_add(sext(a1, sew)) as u64,
            F6_VWSUB => sext(a2, sew).wrapping_sub(sext(a1, sew)) as u64,
            F6_VWADDUW => w2.wrapping_add(a1), F6_VWSUBUW => w2.wrapping_sub(a1),
            F6_VWADDW => sext(w2, wide).wrapping_add(sext(a1, sew)) as u64,
            F6_VWSUBW => sext(w2, wide).wrapping_sub(sext(a1, sew)) as u64,
            F6_VWMULU => a2.wrapping_mul(a1),
            F6_VWMULSU => sext(a2, sew).wrapping_mul(a1 as i64) as u64,
            _ => sext(a2, sew).wrapping_mul(sext(a1, sew)) as u64,
        };
        set_e(&mut ex.next, ex.insn.vd, i, wide, r);
    }
    Some(None)
}

fn unbox_f32(raw: u64) -> f32 {
    f32::from_bits(pick(
        (raw & NANBOX_HI) == NANBOX_HI,
        (raw & LOW32_MASK) as u32,
        CANON_F32_NAN,
    ))
}

fn canon_f32(v: f32) -> u64 {
    u64::from(pick(v.is_nan(), CANON_F32_NAN, v.to_bits()))
}

fn canon_f64(v: f64) -> u64 {
    pick(v.is_nan(), CANON_F64_NAN, v.to_bits())
}

fn eval_vfcvt(sew: usize, rs1: usize, raw: u64) -> Option<u64> {
    let rtz = matches!(rs1, RS1_FCVT_RTZ_XUF | RS1_FCVT_RTZ_XF);
    let f = if sew == WORD_B {
        f64::from(f32::from_bits(raw as u32))
    } else {
        f64::from_bits(raw)
    };
    let r = pick(rtz, f.trunc(), f.round_ties_even());
    Some(match (sew, rs1) {
        (WORD_B, RS1_FCVT_FXU) => canon_f32((raw as u32) as f32),
        (WORD_B, RS1_FCVT_FX) => canon_f32((raw as i32) as f32),
        (DWORD_B, RS1_FCVT_FXU) => canon_f64(raw as f64),
        (DWORD_B, RS1_FCVT_FX) => canon_f64((raw as i64) as f64),
        (WORD_B, RS1_FCVT_XUF | RS1_FCVT_RTZ_XUF) => {
            u64::from(pick(r.is_nan(), u32::MAX, r as u32))
        }
        (WORD_B, RS1_FCVT_XF | RS1_FCVT_RTZ_XF) => {
            u64::from(pick(r.is_nan(), i32::MAX, r as i32) as u32)
        }
        (DWORD_B, RS1_FCVT_XUF | RS1_FCVT_RTZ_XUF) => pick(r.is_nan(), u64::MAX, r as u64),
        (DWORD_B, RS1_FCVT_XF | RS1_FCVT_RTZ_XF) => pick(r.is_nan(), i64::MAX, r as i64) as u64,
        _ => return None,
    })
}

fn exec_opf(ex: &mut Exec, form: Form) -> OpResult {
    let sew = ex.vt.sew;
    let f6 = ex.insn.f6;
    if sew != WORD_B && sew != DWORD_B {
        return None;
    }
    let s_bits = pick(
        sew == WORD_B,
        u64::from(unbox_f32(ex.insn.rs1_val).to_bits()),
        ex.insn.rs1_val,
    );
    if form == Form::Vv && f6 == F6_VFMV_FS && ex.insn.rs1 == 0 && ex.insn.vm {
        let v = ex.s2(0);
        return Some(Some(pick(sew == WORD_B, NANBOX_HI | v, v)));
    }
    if form == Form::Vx && f6 == F6_VFMV_FS && ex.insn.vs2 == 0 && ex.insn.vm {
        if ex.vl > 0 {
            ex.put(0, s_bits);
        }
        return Some(None);
    }
    if form == Form::Vx && f6 == F6_VFMV_VF && (!ex.insn.vm || ex.insn.vs2 == 0) {
        for_range! { ex.vstart, ex.vl, i => let v = pick(ex.active(i), s_bits, ex.s2(i)); ex.put(i, v); }
        return Some(None);
    }
    if form == Form::Vv && f6 == F6_VFUNARY0 {
        eval_vfcvt(sew, ex.insn.rs1, 0)?;
        for_active! { ex, i => if let Some(v) = eval_vfcvt(sew, ex.insn.rs1, ex.s2(i)) { ex.put(i, v); } }
        return Some(None);
    }
    if !has(OPF_BIN_F6, f6) || (matches!(f6, F6_VFRDIV | F6_VFRSUB) && form == Form::Vv) {
        return None;
    }
    for_active! { ex, i =>
        let a2 = ex.s2(i); let a1 = pick(form == Form::Vv, ex.s1(i, form, 0), s_bits);
        let out = if sew == WORD_B {
            canon_f32(fbin_op!(f6, f32::from_bits(a2 as u32), f32::from_bits(a1 as u32)))
        } else {
            canon_f64(fbin_op!(f6, f64::from_bits(a2), f64::from_bits(a1)))
        };
        ex.put(i, out);
    }
    Some(None)
}

// SPDX-License-Identifier: MIT OR Apache-2.0
//! Tier-2 Cranelift native 128-bit SIMD lowering for hot RISC-V Vector (`RVV 1.0`, `VLEN = 128`,
//! `LMUL = 1`, unmasked `vm = 1`, unit-stride) `CALLOTHER("riscv_rvv_exec", ...)` instructions.
//!
//! Recognizes unit-stride loads/stores (`vle{8,16,32,64}.v`, `vse{8,16,32,64}.v`), integer
//! arithmetic/bitwise/MAC ops (`vadd.vv/vx/vi`, `vsub.vv/vx`, `vand/vor/vxor.vv/vx/vi`,
//! `vmul.vv/vx`, `vmadd.vv`, `vmacc.vv`), and floating-point arithmetic (`vfadd.vv`, `vfsub.vv`,
//! `vfmul.vv`) and lowers them directly to native Cranelift 128-bit SIMD IR (`I8X16`, `I16X8`,
//! `I32X4`, `I64X2`, `F32X4`, `F64X2`) operating on [`crate::helpers_sysop::JitRvvState`] and the
//! inline data TLB. Any mismatching dynamic configuration (`rvv_ptr == null`, `vstart != 0`,
//! `vill != 0`, `lmul != 1`, `vl != vlmax`, masked, or faulting memory access) bails cleanly to
//! Tier-0 with zero partial commit.

use gndli_core::{ArchId, Endianness};
use gndli_sleigh::{IsaInfo, PcodeInst, PcodeOp};

use crate::pcode_opt::{LowerPolicy, OptOp, RvvOpKind, UniqueComponent, map_operand};

const RVV_USER_OP_NAME: &str = "riscv_rvv_exec";

const OPC_LOAD_FP: u32 = 0x07;
const OPC_STORE_FP: u32 = 0x27;
const OPC_OP_V: u32 = 0x57;
const OPC_MASK: u32 = 0x7f;

const F3_OPIVV: u32 = 0;
const F3_OPFVV: u32 = 1;
const F3_OPMVV: u32 = 2;
const F3_OPIVI: u32 = 3;
const F3_OPIVX: u32 = 4;

const F6_VADD: u32 = 0x00;
const F6_VSUB: u32 = 0x02;
const F6_VAND: u32 = 0x09;
const F6_VOR: u32 = 0x0a;
const F6_VXOR: u32 = 0x0b;
const F6_VMUL: u32 = 0x25;
const F6_VMADD: u32 = 0x29;
const F6_VMACC: u32 = 0x2d;

const F6_VFADD: u32 = 0x00;
const F6_VFSUB: u32 = 0x02;
const F6_VFMUL: u32 = 0x24;

/// Recognizes a single `CALLOTHER("riscv_rvv_exec", raw_word, rs1, rs2)` instruction eligible for
/// Tier-2 native 128-bit SIMD lowering (`vm == 1`, unmasked, unit-stride `nf == 0, mop == 0`).
pub(crate) fn try_lower_rvv_callother(
    raw_ops: &[PcodeInst],
    isa: &IsaInfo,
    comps: &[UniqueComponent],
    policy: LowerPolicy,
    min_regs: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    if !policy.allow_rvv_inline
        || isa.arch != ArchId::Riscv64
        || isa.endian != Endianness::Little
        || raw_ops.len() != 1
    {
        return None;
    }
    let pinst = &raw_ops[0];
    if pinst.op != PcodeOp::CallOther || pinst.output.is_some() || pinst.inputs.len() < 4 {
        return None;
    }
    let uid = pinst.user_op.or_else(|| {
        pinst
            .inputs
            .first()
            .map(|v| gndli_sleigh::UserOpId(v.offset as u32))
    })?;
    if isa.user_op_name(uid)? != RVV_USER_OP_NAME {
        return None;
    }
    let word_vn = pinst.inputs[1];
    if word_vn.space != isa.const_space {
        return None;
    }
    let raw = word_vn.offset as u32;
    let opc = raw & OPC_MASK;
    let vd = ((raw >> 7) & 0x1f) as u8;
    let f3 = (raw >> 12) & 0x7;
    let rs1 = ((raw >> 15) & 0x1f) as u8;
    let vs2 = ((raw >> 20) & 0x1f) as u8;
    let vm = ((raw >> 25) & 1) != 0;
    let f6 = raw >> 26;

    // Only unmasked instructions are lowered inline; masked ops bail cleanly to Tier-0.
    if !vm {
        return None;
    }

    match opc {
        OPC_LOAD_FP | OPC_STORE_FP => {
            let mop = (raw >> 26) & 0x3;
            let mew = (raw >> 28) & 0x1;
            let nf = (raw >> 29) & 0x7;
            if mop != 0 || mew != 0 || nf != 0 || vs2 != 0 {
                return None;
            }
            let eew: u8 = match f3 {
                0 => 1,
                5 => 2,
                6 => 4,
                7 => 8,
                _ => return None,
            };
            let base = match map_operand(pinst.inputs[2], isa, comps, min_regs) {
                Ok(v) => v,
                Err(reason) => return Some(Err(reason)),
            };
            let kind = if opc == OPC_LOAD_FP {
                RvvOpKind::Vle { eew }
            } else {
                RvvOpKind::Vse { eew }
            };
            Some(Ok(vec![OptOp::RvvOp {
                kind,
                vd,
                vs2: 0,
                vs1_or_imm: 0,
                scalar: Some(base),
            }]))
        }
        OPC_OP_V => {
            let (kind, vs1_or_imm, need_scalar) = match (f3, f6) {
                (F3_OPIVV, F6_VADD) => (RvvOpKind::VaddVv, rs1, false),
                (F3_OPIVV, F6_VSUB) => (RvvOpKind::VsubVv, rs1, false),
                (F3_OPIVV, F6_VAND) => (RvvOpKind::VandVv, rs1, false),
                (F3_OPIVV, F6_VOR) => (RvvOpKind::VorVv, rs1, false),
                (F3_OPIVV, F6_VXOR) => (RvvOpKind::VxorVv, rs1, false),
                (F3_OPIVX, F6_VADD) => (RvvOpKind::VaddVx, 0, true),
                (F3_OPIVX, F6_VSUB) => (RvvOpKind::VsubVx, 0, true),
                (F3_OPIVX, F6_VAND) => (RvvOpKind::VandVx, 0, true),
                (F3_OPIVX, F6_VOR) => (RvvOpKind::VorVx, 0, true),
                (F3_OPIVX, F6_VXOR) => (RvvOpKind::VxorVx, 0, true),
                (F3_OPIVI, F6_VADD) => (RvvOpKind::VaddVi, rs1, false),
                (F3_OPIVI, F6_VAND) => (RvvOpKind::VandVi, rs1, false),
                (F3_OPIVI, F6_VOR) => (RvvOpKind::VorVi, rs1, false),
                (F3_OPIVI, F6_VXOR) => (RvvOpKind::VxorVi, rs1, false),
                (F3_OPMVV, F6_VMUL) => (RvvOpKind::VmulVv, rs1, false),
                (F3_OPMVV, F6_VMADD) => (RvvOpKind::VmaddVv, rs1, false),
                (F3_OPMVV, F6_VMACC) => (RvvOpKind::VmaccVv, rs1, false),
                (F3_OPFVV, F6_VFADD) => (RvvOpKind::VfaddVv, rs1, false),
                (F3_OPFVV, F6_VFSUB) => (RvvOpKind::VfsubVv, rs1, false),
                (F3_OPFVV, F6_VFMUL) => (RvvOpKind::VfmulVv, rs1, false),
                _ => return None,
            };
            let scalar = if need_scalar {
                match map_operand(pinst.inputs[2], isa, comps, min_regs) {
                    Ok(v) => Some(v),
                    Err(reason) => return Some(Err(reason)),
                }
            } else {
                None
            };
            Some(Ok(vec![OptOp::RvvOp {
                kind,
                vd,
                vs2,
                vs1_or_imm,
                scalar,
            }]))
        }
        _ => None,
    }
}

/// Parameters for [`emit_rvv_op`].
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
#[derive(Clone, Copy)]
pub(crate) struct RvvEmitArgs {
    pub(crate) kind: RvvOpKind,
    pub(crate) vd: u8,
    pub(crate) vs2: u8,
    pub(crate) vs1_or_imm: u8,
    pub(crate) scalar: Option<crate::pcode_opt::OptOperand>,
    pub(crate) bail_blk: cranelift_codegen::ir::Block,
    pub(crate) fault_blk: cranelift_codegen::ir::Block,
    pub(crate) direct_smc_blk: Option<cranelift_codegen::ir::Block>,
}

/// Emits native 128-bit Cranelift SIMD IR for [`OptOp::RvvOp`] with fast dynamic guards on
/// `rvv_ptr`, `vstart == 0`, `LMUL == 1`, `vill == 0`, and `vl == vlmax`.
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
pub(crate) fn emit_rvv_op(
    b: &mut cranelift_frontend::FunctionBuilder<'_>,
    env: &mut crate::tier2_emit::LowerEnv,
    args: RvvEmitArgs,
) {
    use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
    use cranelift_codegen::ir::{Endianness as ClifEnd, InstBuilder, MemFlagsData, Value, types};

    use crate::abi::shadow_frame_off;
    use crate::helpers_sysop::rvv_off;
    use crate::tier2_emit::read_operand;
    use crate::tier2_mem::{emit_load_ram_pair, emit_store_ram_pair};

    let bc = MemFlagsData::new().with_endianness(ClifEnd::Little);
    let bail = |b: &mut cranelift_frontend::FunctionBuilder<'_>, cond: Value| {
        let ok = b.create_block();
        b.ins().brif(cond, args.bail_blk, &[], ok, &[]);
        b.switch_to_block(ok);
    };

    if !env.fp_caps.has_simd128
        && !matches!(args.kind, RvvOpKind::Vle { .. } | RvvOpKind::Vse { .. })
    {
        let always = b.ins().iconst(types::I8, 1);
        bail(b, always);
        return;
    }

    let rvv_ptr = b.ins().load(
        env.ptr_ty,
        env.flags.vm_ro,
        env.ctx_ptr,
        shadow_frame_off::RVV_PTR as i32,
    );
    let null_rvv = b.ins().icmp_imm_s(IntCC::Equal, rvv_ptr, 0);
    bail(b, null_rvv);

    let vstart = b
        .ins()
        .load(types::I64, env.flags.rvv, rvv_ptr, rvv_off::VSTART as i32);
    let nz_vstart = b.ins().icmp_imm_s(IntCC::NotEqual, vstart, 0);
    bail(b, nz_vstart);

    let vtype = b
        .ins()
        .load(types::I64, env.flags.rvv, rvv_ptr, rvv_off::VTYPE as i32);
    let vl = b
        .ins()
        .load(types::I64, env.flags.rvv, rvv_ptr, rvv_off::VL as i32);

    let vd_off = (rvv_off::V + usize::from(args.vd) * 16) as i32;
    let vs2_off = (rvv_off::V + usize::from(args.vs2) * 16) as i32;
    let vs1_off = (rvv_off::V + usize::from(args.vs1_or_imm) * 16) as i32;

    match args.kind {
        RvvOpKind::Vle { eew } | RvvOpKind::Vse { eew } => {
            let expected_vsew = i64::from(eew.trailing_zeros()) << 3;
            let expected_vl = 16i64 / i64::from(eew);
            // Mask off `vta`/`vma` (bits [7:6]); require `vill == 0`, reserved == 0, `lmul == 1`,
            // `sew == eew`, and full 128-bit `vl == 16 / eew`.
            let vt_masked = b.ins().band_imm_s(vtype, !0xC0i64);
            let bad_vt = b
                .ins()
                .icmp_imm_s(IntCC::NotEqual, vt_masked, expected_vsew);
            let bad_vl = b.ins().icmp_imm_s(IntCC::NotEqual, vl, expected_vl);
            let bad = b.ins().bor(bad_vt, bad_vl);
            bail(b, bad);

            env.flush_dirty_reg_cache(b);
            let addr = read_operand(
                b,
                env,
                args.scalar
                    .unwrap_or(crate::pcode_opt::OptOperand::Const { value: 0, size: 8 }),
            );
            if matches!(args.kind, RvvOpKind::Vle { .. }) {
                let pair = emit_load_ram_pair(b, env, addr, args.fault_blk);
                let _s0 = b.ins().store(env.flags.rvv, pair.lo, rvv_ptr, vd_off);
                let _s1 = b.ins().store(env.flags.rvv, pair.hi, rvv_ptr, vd_off + 8);
            } else {
                let lo = b.ins().load(types::I64, env.flags.rvv, rvv_ptr, vd_off);
                let hi = b.ins().load(types::I64, env.flags.rvv, rvv_ptr, vd_off + 8);
                emit_store_ram_pair(b, env, addr, lo, hi, args.fault_blk, args.direct_smc_blk);
            }
            return;
        }
        _ => {}
    }

    // Require `vill == 0`, reserved bits == 0, `vsew in 0..=3`, `vlmul == 0` (`LMUL == 1`),
    // ignoring `vta`/`vma` bits [7:6].
    let vt_check = b.ins().band_imm_s(vtype, !0xD8i64);
    let bad_vt = b.ins().icmp_imm_s(IntCC::NotEqual, vt_check, 0);
    let vsew = b.ins().ushr_imm_s(vtype, 3);
    let vsew = b.ins().band_imm_s(vsew, 3);
    let sixteen = b.ins().iconst(types::I64, 16);
    let vlmax = b.ins().ushr(sixteen, vsew);
    let bad_vl = b.ins().icmp(IntCC::NotEqual, vl, vlmax);
    let bad_cfg = b.ins().bor(bad_vt, bad_vl);
    bail(b, bad_cfg);

    // Bitwise vector-vector ops are SEW-independent across a full 128-bit register.
    if matches!(
        args.kind,
        RvvOpKind::VandVv | RvvOpKind::VorVv | RvvOpKind::VxorVv
    ) {
        let a = b.ins().load(types::I64X2, env.flags.rvv, rvv_ptr, vs2_off);
        let rhs = b.ins().load(types::I64X2, env.flags.rvv, rvv_ptr, vs1_off);
        let res = match args.kind {
            RvvOpKind::VandVv => b.ins().band(a, rhs),
            RvvOpKind::VorVv => b.ins().bor(a, rhs),
            _ => b.ins().bxor(a, rhs),
        };
        let _st = b.ins().store(env.flags.rvv, res, rvv_ptr, vd_off);
        return;
    }

    // Floating-point vector ops (`e32` = `F32X4` or `e64` = `F64X2`), with canonical NaN outputs
    // matching `overlay_rvv.rs` and `fp_ok` guard avoiding MXCSR pollution under mixed strict FP.
    if matches!(
        args.kind,
        RvvOpKind::VfaddVv | RvvOpKind::VfsubVv | RvvOpKind::VfmulVv
    ) {
        let fp_ok = b
            .ins()
            .uload8(types::I32, env.flags.rvv, rvv_ptr, rvv_off::FP_OK as i32);
        let fp_blocked = b.ins().icmp_imm_s(IntCC::Equal, fp_ok, 0);
        let bad_sew = b.ins().icmp_imm_s(IntCC::UnsignedLessThan, vsew, 2);
        let bad_fp = b.ins().bor(fp_blocked, bad_sew);
        bail(b, bad_fp);

        let is_f32 = b.ins().icmp_imm_s(IntCC::Equal, vsew, 2);
        let f32_blk = b.create_block();
        let f64_blk = b.create_block();
        let done_blk = b.create_block();
        b.ins().brif(is_f32, f32_blk, &[], f64_blk, &[]);

        b.switch_to_block(f32_blk);
        {
            let a = b.ins().load(types::F32X4, env.flags.rvv, rvv_ptr, vs2_off);
            let rhs = b.ins().load(types::F32X4, env.flags.rvv, rvv_ptr, vs1_off);
            let raw = match args.kind {
                RvvOpKind::VfaddVv => b.ins().fadd(a, rhs),
                RvvOpKind::VfsubVv => b.ins().fsub(a, rhs),
                _ => b.ins().fmul(a, rhs),
            };
            let is_nan = b.ins().fcmp(FloatCC::Unordered, raw, raw);
            let raw_i = b.ins().bitcast(types::I32X4, bc, raw);
            let cn = b.ins().iconst(types::I32, 0x7fc0_0000);
            let cn_v = b.ins().splat(types::I32X4, cn);
            let clean = b.ins().bitselect(is_nan, cn_v, raw_i);
            let _st = b.ins().store(env.flags.rvv, clean, rvv_ptr, vd_off);
            b.ins().jump(done_blk, &[]);
        }

        b.switch_to_block(f64_blk);
        {
            let a = b.ins().load(types::F64X2, env.flags.rvv, rvv_ptr, vs2_off);
            let rhs = b.ins().load(types::F64X2, env.flags.rvv, rvv_ptr, vs1_off);
            let raw = match args.kind {
                RvvOpKind::VfaddVv => b.ins().fadd(a, rhs),
                RvvOpKind::VfsubVv => b.ins().fsub(a, rhs),
                _ => b.ins().fmul(a, rhs),
            };
            let is_nan = b.ins().fcmp(FloatCC::Unordered, raw, raw);
            let raw_i = b.ins().bitcast(types::I64X2, bc, raw);
            let cn = b.ins().iconst(types::I64, 0x7ff8_0000_0000_0000u64 as i64);
            let cn_v = b.ins().splat(types::I64X2, cn);
            let clean = b.ins().bitselect(is_nan, cn_v, raw_i);
            let _st = b.ins().store(env.flags.rvv, clean, rvv_ptr, vd_off);
            b.ins().jump(done_blk, &[]);
        }

        b.switch_to_block(done_blk);
        return;
    }

    // Polymorphic integer ALU/MAC ops across `vsew` in `{0: I8X16, 1: I16X8, 2: I32X4, 3: I64X2}`.
    let scalar_val = args.scalar.map(|s| read_operand(b, env, s));
    let simm5_i64 = i64::from(((args.vs1_or_imm as i8) << 3) >> 3);

    let b_e8 = b.create_block();
    let b_e16 = b.create_block();
    let b_e32 = b.create_block();
    let b_e64 = b.create_block();
    let b_hi = b.create_block();
    let b_lo = b.create_block();
    let done_blk = b.create_block();

    let is_hi = b
        .ins()
        .icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, vsew, 2);
    b.ins().brif(is_hi, b_hi, &[], b_lo, &[]);

    b.switch_to_block(b_lo);
    let is_e8 = b.ins().icmp_imm_s(IntCC::Equal, vsew, 0);
    b.ins().brif(is_e8, b_e8, &[], b_e16, &[]);

    b.switch_to_block(b_hi);
    let is_e32 = b.ins().icmp_imm_s(IntCC::Equal, vsew, 2);
    b.ins().brif(is_e32, b_e32, &[], b_e64, &[]);

    let lanes = [
        (b_e8, types::I8X16, types::I8),
        (b_e16, types::I16X8, types::I16),
        (b_e32, types::I32X4, types::I32),
        (b_e64, types::I64X2, types::I64),
    ];

    for (blk, vty, lty) in lanes {
        b.switch_to_block(blk);
        let a2 = b.ins().load(vty, env.flags.rvv, rvv_ptr, vs2_off);
        let rhs = match args.kind {
            RvvOpKind::VaddVv
            | RvvOpKind::VsubVv
            | RvvOpKind::VmulVv
            | RvvOpKind::VmaddVv
            | RvvOpKind::VmaccVv => b.ins().load(vty, env.flags.rvv, rvv_ptr, vs1_off),
            RvvOpKind::VaddVx
            | RvvOpKind::VsubVx
            | RvvOpKind::VandVx
            | RvvOpKind::VorVx
            | RvvOpKind::VxorVx => {
                let sv = scalar_val.unwrap_or_else(|| b.ins().iconst(types::I64, 0));
                let lane_s = if lty == types::I64 {
                    sv
                } else {
                    b.ins().ireduce(lty, sv)
                };
                b.ins().splat(vty, lane_s)
            }
            RvvOpKind::VaddVi | RvvOpKind::VandVi | RvvOpKind::VorVi | RvvOpKind::VxorVi => {
                let c = b.ins().iconst(lty, simm5_i64);
                b.ins().splat(vty, c)
            }
            _ => a2,
        };
        let res = match args.kind {
            RvvOpKind::VaddVv | RvvOpKind::VaddVx | RvvOpKind::VaddVi => b.ins().iadd(a2, rhs),
            RvvOpKind::VsubVv | RvvOpKind::VsubVx => b.ins().isub(a2, rhs),
            RvvOpKind::VandVx | RvvOpKind::VandVi => b.ins().band(a2, rhs),
            RvvOpKind::VorVx | RvvOpKind::VorVi => b.ins().bor(a2, rhs),
            RvvOpKind::VxorVx | RvvOpKind::VxorVi => b.ins().bxor(a2, rhs),
            RvvOpKind::VmulVv => emit_vec_imul(b, vty, a2, rhs, bc),
            RvvOpKind::VmaddVv => {
                // `vd = vs1 * vd + vs2`
                let vd_v = b.ins().load(vty, env.flags.rvv, rvv_ptr, vd_off);
                let prod = emit_vec_imul(b, vty, rhs, vd_v, bc);
                b.ins().iadd(prod, a2)
            }
            RvvOpKind::VmaccVv => {
                // `vd = vs1 * vs2 + vd`
                let vd_v = b.ins().load(vty, env.flags.rvv, rvv_ptr, vd_off);
                let prod = emit_vec_imul(b, vty, rhs, a2, bc);
                b.ins().iadd(prod, vd_v)
            }
            _ => a2,
        };
        let _st = b.ins().store(env.flags.rvv, res, rvv_ptr, vd_off);
        b.ins().jump(done_blk, &[]);
    }

    b.switch_to_block(done_blk);
}

#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
fn emit_vec_imul(
    b: &mut cranelift_frontend::FunctionBuilder<'_>,
    vty: cranelift_codegen::ir::Type,
    lhs: cranelift_codegen::ir::Value,
    rhs: cranelift_codegen::ir::Value,
    bc: cranelift_codegen::ir::MemFlagsData,
) -> cranelift_codegen::ir::Value {
    use cranelift_codegen::ir::{InstBuilder, types};

    if vty == types::I8X16 {
        // Portable byte-lane multiply via even/odd `I16X8` lanes (works on all host ISAs without
        // requiring native `I8X16` multiply lowering in Cranelift).
        let a16 = b.ins().bitcast(types::I16X8, bc, lhs);
        let b16 = b.ins().bitcast(types::I16X8, bc, rhs);
        let mask_c = b.ins().iconst(types::I16, 0x00FF);
        let mask_v = b.ins().splat(types::I16X8, mask_c);
        let a_even = b.ins().band(a16, mask_v);
        let b_even = b.ins().band(b16, mask_v);
        let p_even = b.ins().imul(a_even, b_even);
        let even_out = b.ins().band(p_even, mask_v);

        let sh8 = b.ins().iconst(types::I32, 8);
        let a_odd = b.ins().ushr(a16, sh8);
        let b_odd = b.ins().ushr(b16, sh8);
        let p_odd = b.ins().imul(a_odd, b_odd);
        let odd_out = b.ins().ishl(p_odd, sh8);

        let merged = b.ins().bor(even_out, odd_out);
        b.ins().bitcast(types::I8X16, bc, merged)
    } else if vty == types::I64X2 {
        // Two native scalar 64-bit multiplies (faster than SSE4.1 `I64X2` emulated multiply).
        let a0 = b.ins().extractlane(lhs, 0);
        let a1 = b.ins().extractlane(lhs, 1);
        let b0 = b.ins().extractlane(rhs, 0);
        let b1 = b.ins().extractlane(rhs, 1);
        let p0 = b.ins().imul(a0, b0);
        let p1 = b.ins().imul(a1, b1);
        let v = b.ins().splat(types::I64X2, p0);
        b.ins().insertlane(v, p1, 1)
    } else {
        b.ins().imul(lhs, rhs)
    }
}

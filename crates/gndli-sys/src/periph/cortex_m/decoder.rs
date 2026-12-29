//! Clean-room ARMv8-M / Cortex-M33 [`Decoder`] wrapper fixing Ghidra 12.2 `ARM8m_le.sla`
//! semantic gaps, adding `CONTROL.FPCA` tracking, and inserting inline `MSPLIM`/`PSPLIM` guards.
//!
//! Normal instructions remain untouched for full decode-cache and JIT throughput.

#![forbid(unsafe_code)]

use std::sync::Arc;

use gndli_core::{Address, AddressSpaceId, ArchId, Endianness, Varnode};
use gndli_sleigh::{
    ContextFieldDef, ContextState, DecodedInst, Decoder, IsaInfo, PcodeInst, PcodeOp, SleighError,
    UserOpId,
};

use crate::arm_sys_dec::ARM_SYS_USEROP_NAME;

use super::cm_shadow_regs;

/// Synthetic `CALLOTHER` userop dispatched by [`CortexMSysDecoder`] for M-profile ops.
pub(crate) const CM_SYS_USEROP_NAME: &str = "__gndli_cm_sys";

/// Opcode tag: Thumb-2 `MRS Rd, SYSm`.
pub(crate) const CM_OP_MRS: u64 = 0x101;
/// Opcode tag: Thumb-2 `MSR SYSm, Rn`.
pub(crate) const CM_OP_MSR: u64 = 0x102;
/// Opcode tag: Thumb-16 `CPSIE`/`CPSID {i,f}`.
pub(crate) const CM_OP_CPS: u64 = 0x103;
/// Opcode tag: `SEV` (broadcast event to all cores).
pub(crate) const CM_OP_SEV: u64 = 0x104;
/// Opcode tag: `SEVL` (set local core event register).
pub(crate) const CM_OP_SEVL: u64 = 0x105;
/// Opcode tag: `WFE` (wait for event with Event Register semantics).
pub(crate) const CM_OP_WFE: u64 = 0x106;
/// Opcode tag: `WFI` (wait for interrupt, wakes ignoring `PRIMASK`).
pub(crate) const CM_OP_WFI: u64 = 0x107;
/// Opcode tag: `VCVT{R}/{A,N,P,M}.{U32,S32}.F32` exact saturating float-to-int.
pub(crate) const CM_OP_VCVT_F32_TO_I32: u64 = 0x108;
/// Opcode tag: `QADD`/`QDADD`/`QSUB`/`QDSUB` 64-bit saturating add/sub.
pub(crate) const CM_OP_QSAT_ARITH: u64 = 0x109;
/// Opcode tag: `USAT`/`SSAT` 64-bit pre-shift saturating clamp.
pub(crate) const CM_OP_USAT_SSAT: u64 = 0x10a;
/// Opcode tag: invalidate cross-core exclusive monitor at `Rn` (emitted on `STL*`).
pub(crate) const CM_OP_INV_EXCL: u64 = 0x10b;
/// Opcode tag: ARMv8-M stack limit overflow (`SP < active_splim`).
pub(crate) const CM_OP_STKOF: u64 = 0x10c;
/// Opcode tag: Cortex-M `SVC #imm` (forwarded from `software_interrupt`).
pub(crate) const CM_OP_SVC: u64 = 0x10d;
/// Opcode tag: Cortex-M `UDF` / `TRAP` (forwarded from `software_udf`).
pub(crate) const CM_OP_UDF: u64 = 0x10e;
/// Opcode tag: Cortex-M exclusive load (`LDREX*` / `LDAEX*`).
pub(crate) const CM_OP_LDREX: u64 = 0x10f;
/// Opcode tag: Cortex-M exclusive store (`STREX*` / `STLEX*`).
pub(crate) const CM_OP_STREX: u64 = 0x110;
/// Opcode tag: Cortex-M `CONTROL` privilege-level sync after `MSR CONTROL`.
pub(crate) const CM_OP_SYNC_PRIV: u64 = 0x111;

const GPR_NAMES: [&str; 16] = [
    "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10", "r11", "r12", "sp", "lr",
    "pc",
];

const FPSCR_V_BIT: u64 = 1 << 28;
const SP_IDX: usize = 13;
const THUMB32_PREFIX_MIN: u16 = 0x1d;
const UNIQ_PATCH_BASE_OFFSET: u64 = 0x0e00;
const UNIQ_SLOT_STRIDE: u64 = 16;

/// Thin [`Decoder`] adapter enforcing ARMv8-M / Cortex-M33 architectural semantics.
pub struct CortexMSysDecoder {
    inner: Arc<dyn Decoder>,
    isa: IsaInfo,
    digest: [u8; 32],
    cm_uid: UserOpId,
    vcvt_s_uid: UserOpId,
    vcvt_u_uid: UserOpId,
    tmode_field: Option<ContextFieldDef>,
    itmode_field: Option<ContextFieldDef>,
    cond_mask_field: Option<ContextFieldDef>,
    cond_full_field: Option<ContextFieldDef>,
    cond_shft_field: Option<ContextFieldDef>,
    condit_field: Option<ContextFieldDef>,
    ram_space: AddressSpaceId,
    const_space: AddressSpaceId,
    uniq_space: AddressSpaceId,
    uniq_base: u64,
    gpr: [Option<Varnode>; 16],
    s_regs: [Option<Varnode>; 32],
    ng_vn: Option<Varnode>,
    zr_vn: Option<Varnode>,
    cy_vn: Option<Varnode>,
    ov_vn: Option<Varnode>,
    q_vn: Option<Varnode>,
    shift_carry_vn: Option<Varnode>,
    fpscr_vn: Option<Varnode>,
    fpca_vn: Varnode,
    splim_vn: Varnode,
    fp_enabled: bool,
    check_stack_limit: bool,
}

impl CortexMSysDecoder {
    /// Wrap `inner` with Cortex-M33 semantic interception (FPCA tracking and `MSPLIM`/`PSPLIM`
    /// checks both enabled). Returns `inner` unchanged if `inner` is not little-endian ARM/Thumb.
    #[must_use]
    pub fn wrap(inner: Arc<dyn Decoder>) -> Arc<dyn Decoder> {
        Self::wrap_with_options(inner, true, true)
    }

    /// Wrap `inner` with explicit control over FPCA tracking and inline stack-limit checking.
    #[must_use]
    pub fn wrap_with_options(
        inner: Arc<dyn Decoder>,
        fp_enabled: bool,
        check_stack_limit: bool,
    ) -> Arc<dyn Decoder> {
        let base_isa = inner.isa_info();
        if !matches!(base_isa.arch, ArchId::Arm | ArchId::Thumb)
            || base_isa.endian != Endianness::Little
        {
            return inner;
        }
        let shadow = cm_shadow_regs(base_isa);
        let mut isa = base_isa.clone();
        // Register `ARM_SYS_USEROP_NAME` as well so `Chip::has_irq_unmask_hook` is `true`
        // (avoids single-stepping every instruction while an IRQ is masked).
        let _arm_uid = ensure_userop(&mut isa, ARM_SYS_USEROP_NAME);
        let cm_uid = ensure_userop(&mut isa, CM_SYS_USEROP_NAME);
        let vcvt_s_uid = ensure_userop(&mut isa, "VectorFloatToSigned");
        let vcvt_u_uid = ensure_userop(&mut isa, "VectorFloatToUnsigned");

        let mut gpr = [None; 16];
        for (i, name) in GPR_NAMES.iter().enumerate() {
            gpr[i] = isa.registers.varnode_by_name(name);
        }
        let s_regs: [Option<Varnode>; 32] = core::array::from_fn(|i| {
            let name = format!("s{i}");
            isa.registers.varnode_by_name(&name)
        });
        let uniq_base = if isa.unique_base == 0 {
            UNIQ_PATCH_BASE_OFFSET
        } else {
            isa.unique_base.wrapping_add(UNIQ_PATCH_BASE_OFFSET)
        };
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"gndli-cortex-m-sys-dec-v4\0");
        hasher.update(&[u8::from(fp_enabled), u8::from(check_stack_limit)]);
        hasher.update(&inner.spec_digest());
        let digest = *hasher.finalize().as_bytes();

        let tmode_field = isa.context_field("TMode").cloned();
        let itmode_field = isa.context_field("itmode").cloned();
        let cond_mask_field = isa.context_field("cond_mask").cloned();
        let cond_full_field = isa.context_field("cond_full").cloned();
        let cond_shft_field = isa.context_field("cond_shft").cloned();
        let condit_field = isa.context_field("condit").cloned();
        let ram_space = isa.default_space;
        let const_space = isa.const_space;
        let uniq_space = isa.unique_space;
        let reg_space = isa.register_space;
        let ng_vn = isa.registers.varnode_by_name("NG");
        let zr_vn = isa.registers.varnode_by_name("ZR");
        let cy_vn = isa.registers.varnode_by_name("CY");
        let ov_vn = isa.registers.varnode_by_name("OV");
        let q_vn = isa.registers.varnode_by_name("Q");
        let shift_carry_vn = isa.registers.varnode_by_name("shift_carry");
        let fpscr_vn = isa.registers.varnode_by_name("fpscr");

        Arc::new(Self {
            inner,
            isa,
            digest,
            cm_uid,
            vcvt_s_uid,
            vcvt_u_uid,
            tmode_field,
            itmode_field,
            cond_mask_field,
            cond_full_field,
            cond_shft_field,
            condit_field,
            ram_space,
            const_space,
            uniq_space,
            uniq_base,
            gpr,
            s_regs,
            ng_vn,
            zr_vn,
            cy_vn,
            ov_vn,
            q_vn,
            shift_carry_vn,
            fpscr_vn,
            fpca_vn: Varnode {
                space: reg_space,
                offset: shadow.fpca_offset,
                size: 1,
            },
            splim_vn: Varnode {
                space: reg_space,
                offset: shadow.splim_offset,
                size: 4,
            },
            fp_enabled,
            check_stack_limit,
        })
    }

    #[inline]
    const fn c(&self, val: u64, size: u32) -> Varnode {
        Varnode {
            space: self.const_space,
            offset: val,
            size,
        }
    }

    #[inline]
    const fn u(&self, slot: u64, size: u32) -> Varnode {
        Varnode {
            space: self.uniq_space,
            offset: self.uniq_base.wrapping_add(slot * UNIQ_SLOT_STRIDE),
            size,
        }
    }

    fn callother_op(&self, kind: u64, word: u32, extra: u64) -> PcodeInst {
        PcodeInst {
            op: PcodeOp::CallOther,
            output: None,
            inputs: vec![
                self.c(u64::from(self.cm_uid.0), 4),
                self.c(kind, 4),
                self.c(u64::from(word), 4),
                self.c(extra, 4),
            ],
            target_space: None,
            user_op: Some(self.cm_uid),
        }
    }

    fn is_thumb(&self, ctx: ContextState) -> bool {
        self.tmode_field
            .as_ref()
            .is_none_or(|f| matches!(ctx.get(f), Ok(v) if v != 0))
    }

    fn in_it_block(&self, ctx: ContextState) -> bool {
        let it = self
            .itmode_field
            .as_ref()
            .is_some_and(|f| matches!(ctx.get(f), Ok(v) if v != 0));
        let mask = self
            .cond_mask_field
            .as_ref()
            .is_some_and(|f| matches!(ctx.get(f), Ok(v) if v != 0));
        it || mask
    }

    fn leading_it_prefix_len(&self, d: &DecodedInst, entry_ctx: ContextState) -> usize {
        if !self.in_it_block(entry_ctx) {
            return 0;
        }
        let next_off = d.addr.offset.wrapping_add(u64::from(d.len));
        for (idx, op) in d.ops.iter().enumerate() {
            if op.op == PcodeOp::CBranch
                && op
                    .inputs
                    .first()
                    .is_some_and(|v| v.space == self.ram_space && v.offset == next_off)
            {
                return idx + 1;
            }
            if matches!(op.op, PcodeOp::CallOther | PcodeOp::Load | PcodeOp::Store) {
                return 0;
            }
        }
        0
    }

    fn rewrite_with_cm_op(
        &self,
        d: &mut DecodedInst,
        entry_ctx: ContextState,
        kind: u64,
        word: u32,
        extra: u64,
    ) {
        let keep = self.leading_it_prefix_len(d, entry_ctx);
        d.ops.truncate(keep);
        d.ops.push(self.callother_op(kind, word, extra));
    }

    /// Reconstruct IT-block predicate skip and updated `next_context` for Thumb-2 instructions
    /// (`USAT`/`SSAT`) whose Ghidra 12.2 SLEIGH constructors omit `ItCond`.
    fn prepend_missing_it_guard(&self, d: &mut DecodedInst, entry_ctx: ContextState) {
        let (Some(f_it), Some(f_mask), Some(f_full), Some(f_shft), Some(f_condit)) = (
            &self.itmode_field,
            &self.cond_mask_field,
            &self.cond_full_field,
            &self.cond_shft_field,
            &self.condit_field,
        ) else {
            return;
        };
        let itmode = entry_ctx.get(f_it).unwrap_or(0);
        let mask = entry_ctx.get(f_mask).unwrap_or(0);
        if mask == 0 && itmode == 0 {
            return;
        }
        // Per `ARM.sinc:297`, `itmode=1` means the previous IT instruction just completed:
        // the wrapper rule shifts `cond_shft <<= 1` and clears `itmode=0` before matching.
        let mut cur_ctx = entry_ctx;
        if itmode != 0 {
            if mask == 0x8 {
                if let Ok(cleared) = cur_ctx.with_field(f_condit, 0) {
                    cur_ctx = cleared;
                }
            } else {
                let shft = (cur_ctx.get(f_shft).unwrap_or(0) << 1) & 0x1f;
                if let Ok(c1) = cur_ctx.with_field(f_shft, shft)
                    && let Ok(c2) = c1.with_field(f_it, 0)
                {
                    cur_ctx = c2;
                }
            }
        }
        let eff_mask = cur_ctx.get(f_mask).unwrap_or(0);
        if eff_mask == 0 {
            return;
        }
        let cc = cur_ctx.get(f_full).unwrap_or(14) as usize;
        let next_off = d.addr.offset.wrapping_add(u64::from(d.len));
        let mut guard_ops = Vec::with_capacity(6);
        if cc < 14
            && let Some(cond_vn) = self.emit_cond_true(&mut guard_ops, cc)
        {
            let not_cond = self.u(5, 1);
            guard_ops.push(PcodeInst {
                op: PcodeOp::BoolNegate,
                output: Some(not_cond),
                inputs: vec![cond_vn],
                target_space: None,
                user_op: None,
            });
            guard_ops.push(PcodeInst {
                op: PcodeOp::CBranch,
                output: None,
                inputs: vec![
                    Varnode {
                        space: self.ram_space,
                        offset: next_off,
                        size: 4,
                    },
                    not_cond,
                ],
                target_space: None,
                user_op: None,
            });
        }
        guard_ops.append(&mut d.ops);
        d.ops = guard_ops;

        // Advance `next_context`: `cond_mask == 8` finishes the IT block, else keep `itmode = 1`.
        let mut next_ctx =
            cur_ctx.apply_noflow_clear(self.isa.noflow_mask, self.isa.default_context);
        if eff_mask != 0x8
            && let Ok(with_it) = cur_ctx.with_field(f_it, 1)
            && let Ok(condit_val) = with_it.get(f_condit)
            && let Ok(updated) = next_ctx.with_field(f_condit, condit_val)
        {
            next_ctx = updated;
        }
        d.next_context = next_ctx;
    }

    fn emit_cond_true(&self, ops: &mut Vec<PcodeInst>, cc: usize) -> Option<Varnode> {
        let ng = self.ng_vn?;
        let zr = self.zr_vn?;
        let cy = self.cy_vn?;
        let ov = self.ov_vn?;
        let dst = self.u(4, 1);
        let t0 = self.u(3, 1);
        let t1 = self.u(2, 1);
        let bin = |op: PcodeOp, out: Varnode, a: Varnode, b: Varnode| PcodeInst {
            op,
            output: Some(out),
            inputs: vec![a, b],
            target_space: None,
            user_op: None,
        };
        let un = |op: PcodeOp, out: Varnode, a: Varnode| PcodeInst {
            op,
            output: Some(out),
            inputs: vec![a],
            target_space: None,
            user_op: None,
        };
        match cc {
            0 => ops.push(un(PcodeOp::Copy, dst, zr)),
            1 => ops.push(un(PcodeOp::BoolNegate, dst, zr)),
            2 => ops.push(un(PcodeOp::Copy, dst, cy)),
            3 => ops.push(un(PcodeOp::BoolNegate, dst, cy)),
            4 => ops.push(un(PcodeOp::Copy, dst, ng)),
            5 => ops.push(un(PcodeOp::BoolNegate, dst, ng)),
            6 => ops.push(un(PcodeOp::Copy, dst, ov)),
            7 => ops.push(un(PcodeOp::BoolNegate, dst, ov)),
            8 => {
                ops.push(un(PcodeOp::BoolNegate, t0, zr));
                ops.push(bin(PcodeOp::BoolAnd, dst, cy, t0));
            }
            9 => {
                ops.push(un(PcodeOp::BoolNegate, t0, cy));
                ops.push(bin(PcodeOp::BoolOr, dst, t0, zr));
            }
            10 => ops.push(bin(PcodeOp::IntEqual, dst, ng, ov)),
            11 => ops.push(bin(PcodeOp::IntNotEqual, dst, ng, ov)),
            12 => {
                ops.push(bin(PcodeOp::IntEqual, t0, ng, ov));
                ops.push(un(PcodeOp::BoolNegate, t1, zr));
                ops.push(bin(PcodeOp::BoolAnd, dst, t1, t0));
            }
            13 => {
                ops.push(bin(PcodeOp::IntNotEqual, t0, ng, ov));
                ops.push(bin(PcodeOp::BoolOr, dst, zr, t0));
            }
            _ => return None,
        }
        Some(dst)
    }

    fn patch_missing_shift_carry(&self, d: &mut DecodedInst) {
        let (Some(cy), Some(zr), Some(sc)) = (self.cy_vn, self.zr_vn, self.shift_carry_vn) else {
            return;
        };
        if has_relative_branch_to_end(d, self.const_space) {
            return;
        }
        let mut wrote_sc = false;
        let mut wrote_zr = false;
        for op in &d.ops {
            if let Some(out) = op.output {
                if out == cy {
                    return;
                }
                if out == sc {
                    wrote_sc = true;
                } else if out == zr {
                    wrote_zr = true;
                }
            }
        }
        if wrote_sc && wrote_zr {
            d.ops.push(PcodeInst {
                op: PcodeOp::Copy,
                output: Some(cy),
                inputs: vec![sc],
                target_space: None,
                user_op: None,
            });
        }
    }

    fn patch_vcmp_nan_carry(&self, d: &mut DecodedInst) {
        let Some(fpscr) = self.fpscr_vn else {
            return;
        };
        let t_v = self.u(0, 4);
        let t_c = self.u(1, 4);
        d.ops.push(PcodeInst {
            op: PcodeOp::IntAnd,
            output: Some(t_v),
            inputs: vec![fpscr, self.c(FPSCR_V_BIT, 4)],
            target_space: None,
            user_op: None,
        });
        d.ops.push(PcodeInst {
            op: PcodeOp::IntLeft,
            output: Some(t_c),
            inputs: vec![t_v, self.c(1, 4)],
            target_space: None,
            user_op: None,
        });
        d.ops.push(PcodeInst {
            op: PcodeOp::IntOr,
            output: Some(fpscr),
            inputs: vec![fpscr, t_c],
            target_space: None,
            user_op: None,
        });
    }

    fn append_fpca_mark(&self, d: &mut DecodedInst) {
        if !self.fp_enabled {
            return;
        }
        d.ops.push(PcodeInst {
            op: PcodeOp::Copy,
            output: Some(self.fpca_vn),
            inputs: vec![self.c(1, 1)],
            target_space: None,
            user_op: None,
        });
    }

    fn append_stack_limit_guard(&self, d: &mut DecodedInst) {
        if !self.check_stack_limit {
            return;
        }
        let Some(sp_vn) = self.gpr[SP_IDX] else {
            return;
        };
        let writes_sp = d.ops.iter().any(|op| op.output == Some(sp_vn));
        if !writes_sp || has_relative_branch_to_end(d, self.const_space) {
            return;
        }
        // Skip instructions ending with an unconditional transfer (e.g. `pop {..., pc}`).
        if d.ops.iter().any(|op| {
            matches!(
                op.op,
                PcodeOp::Return
                    | PcodeOp::Branch
                    | PcodeOp::BranchInd
                    | PcodeOp::Call
                    | PcodeOp::CallInd
            )
        }) {
            return;
        }
        let ok = self.u(6, 1);
        let next_off = d.addr.offset.wrapping_add(u64::from(d.len));
        d.ops.push(PcodeInst {
            op: PcodeOp::IntLessEqual,
            output: Some(ok),
            inputs: vec![self.splim_vn, sp_vn],
            target_space: None,
            user_op: None,
        });
        d.ops.push(PcodeInst {
            op: PcodeOp::CBranch,
            output: None,
            inputs: vec![
                Varnode {
                    space: self.ram_space,
                    offset: next_off,
                    size: 4,
                },
                ok,
            ],
            target_space: None,
            user_op: None,
        });
        d.ops.push(self.callother_op(CM_OP_STKOF, 0, 0));
    }

    fn decode_thumb16(&self, d: &mut DecodedInst, h: u16, entry_ctx: ContextState) {
        match h {
            0xbf20 => self.rewrite_with_cm_op(d, entry_ctx, CM_OP_WFE, u32::from(h), 0),
            0xbf30 => self.rewrite_with_cm_op(d, entry_ctx, CM_OP_WFI, u32::from(h), 0),
            0xbf40 => self.rewrite_with_cm_op(d, entry_ctx, CM_OP_SEV, u32::from(h), 0),
            0xbf50 => self.rewrite_with_cm_op(d, entry_ctx, CM_OP_SEVL, u32::from(h), 0),
            _ if (h & 0xffe8) == 0xb660 => {
                self.rewrite_with_cm_op(d, entry_ctx, CM_OP_CPS, u32::from(h), 0);
            }
            _ => {}
        }
    }

    fn emit_clamp_i64(
        &self,
        ops: &mut Vec<PcodeInst>,
        val: Varnode,
        lo: i64,
        hi: i64,
        slot: u64,
    ) -> (Varnode, Varnode) {
        let p = |op: PcodeOp, out: Varnode, inputs: Vec<Varnode>| PcodeInst {
            op,
            output: Some(out),
            inputs,
            target_space: None,
            user_op: None,
        };
        let lt_lo = self.u(slot, 1);
        let gt_hi = self.u(slot + 1, 1);
        let lt_ext = self.u(slot + 2, 8);
        let m_lo = self.u(slot + 3, 8);
        let nm_lo = self.u(slot + 4, 8);
        let after_lo = self.u(slot + 5, 8);
        let gt_ext = self.u(slot + 6, 8);
        let m_hi = self.u(slot + 7, 8);
        let nm_hi = self.u(slot + 8, 8);
        let p_hi = self.u(slot + 9, 8);
        let p_a = self.u(slot + 10, 8);
        let clamped = self.u(slot + 11, 8);
        let sat = self.u(slot + 12, 1);

        ops.push(p(PcodeOp::IntSLess, lt_lo, vec![val, self.c(lo as u64, 8)]));
        ops.push(p(PcodeOp::IntSLess, gt_hi, vec![self.c(hi as u64, 8), val]));
        ops.push(p(PcodeOp::IntZExt, lt_ext, vec![lt_lo]));
        ops.push(p(PcodeOp::Int2Comp, m_lo, vec![lt_ext]));
        ops.push(p(PcodeOp::IntNegate, nm_lo, vec![m_lo]));
        if lo == 0 {
            ops.push(p(PcodeOp::IntAnd, after_lo, vec![val, nm_lo]));
        } else {
            let p_lo = self.u(slot + 13, 8);
            let p_v = self.u(slot + 14, 8);
            ops.push(p(PcodeOp::IntAnd, p_lo, vec![self.c(lo as u64, 8), m_lo]));
            ops.push(p(PcodeOp::IntAnd, p_v, vec![val, nm_lo]));
            ops.push(p(PcodeOp::IntOr, after_lo, vec![p_lo, p_v]));
        }
        ops.push(p(PcodeOp::IntZExt, gt_ext, vec![gt_hi]));
        ops.push(p(PcodeOp::Int2Comp, m_hi, vec![gt_ext]));
        ops.push(p(PcodeOp::IntNegate, nm_hi, vec![m_hi]));
        ops.push(p(PcodeOp::IntAnd, p_hi, vec![self.c(hi as u64, 8), m_hi]));
        ops.push(p(PcodeOp::IntAnd, p_a, vec![after_lo, nm_hi]));
        ops.push(p(PcodeOp::IntOr, clamped, vec![p_hi, p_a]));
        ops.push(p(PcodeOp::BoolOr, sat, vec![lt_lo, gt_hi]));
        (clamped, sat)
    }

    fn emit_sticky_q(&self, ops: &mut Vec<PcodeInst>, sat: Varnode, slot: u64) {
        let Some(q) = self.q_vn else {
            return;
        };
        let sat_sized = if q.size == 1 {
            sat
        } else {
            let ext = self.u(slot, q.size);
            ops.push(PcodeInst {
                op: PcodeOp::IntZExt,
                output: Some(ext),
                inputs: vec![sat],
                target_space: None,
                user_op: None,
            });
            ext
        };
        ops.push(PcodeInst {
            op: PcodeOp::IntOr,
            output: Some(q),
            inputs: vec![q, sat_sized],
            target_space: None,
            user_op: None,
        });
    }

    fn emit_sat16(
        &self,
        ops: &mut Vec<PcodeInst>,
        rn_vn: Varnode,
        rd_vn: Varnode,
        sat_imm: u32,
        is_unsigned: bool,
    ) {
        let p = |op: PcodeOp, out: Varnode, inputs: Vec<Varnode>| PcodeInst {
            op,
            output: Some(out),
            inputs,
            target_space: None,
            user_op: None,
        };
        let (lo, hi) = if is_unsigned {
            (0i64, (1i64 << sat_imm) - 1)
        } else {
            let bits = sat_imm + 1;
            (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1)
        };
        // Low halfword `[15:0]`: sign-extend from `i16`, clamp, and zero-extend low 16 bits.
        let lo16 = self.u(7, 2);
        let lo_i64 = self.u(8, 8);
        ops.push(p(PcodeOp::SubPiece, lo16, vec![rn_vn, self.c(0, 4)]));
        ops.push(p(PcodeOp::IntSExt, lo_i64, vec![lo16]));
        let (lo_clamped, sat1) = self.emit_clamp_i64(ops, lo_i64, lo, hi, 10);
        let lo_out16 = self.u(25, 2);
        let lo_out32 = self.u(26, 4);
        ops.push(p(
            PcodeOp::SubPiece,
            lo_out16,
            vec![lo_clamped, self.c(0, 4)],
        ));
        ops.push(p(PcodeOp::IntZExt, lo_out32, vec![lo_out16]));

        // High halfword `[31:16]`: sign-extend from `i16`, clamp, and shift into `[31:16]`.
        let hi16 = self.u(27, 2);
        let hi_i64 = self.u(28, 8);
        ops.push(p(PcodeOp::SubPiece, hi16, vec![rn_vn, self.c(2, 4)]));
        ops.push(p(PcodeOp::IntSExt, hi_i64, vec![hi16]));
        let (hi_clamped, sat2) = self.emit_clamp_i64(ops, hi_i64, lo, hi, 30);
        let hi_out16 = self.u(45, 2);
        let hi_out32 = self.u(46, 4);
        let hi_shifted = self.u(47, 4);
        ops.push(p(
            PcodeOp::SubPiece,
            hi_out16,
            vec![hi_clamped, self.c(0, 4)],
        ));
        ops.push(p(PcodeOp::IntZExt, hi_out32, vec![hi_out16]));
        ops.push(p(
            PcodeOp::IntLeft,
            hi_shifted,
            vec![hi_out32, self.c(16, 4)],
        ));

        ops.push(p(PcodeOp::IntOr, rd_vn, vec![lo_out32, hi_shifted]));
        let sat_any = self.u(48, 1);
        ops.push(p(PcodeOp::BoolOr, sat_any, vec![sat1, sat2]));
        self.emit_sticky_q(ops, sat_any, 49);
    }

    fn emit_usat_ssat(
        &self,
        ops: &mut Vec<PcodeInst>,
        hw1: u16,
        hw2: u16,
        is_unsigned: bool,
    ) -> bool {
        let rn = (hw1 & 0xf) as usize;
        let rd = ((hw2 >> 8) & 0xf) as usize;
        let (Some(rn_vn), Some(rd_vn)) = (self.gpr[rn], self.gpr[rd]) else {
            return false;
        };
        let sh = ((hw1 >> 5) & 1) != 0;
        let imm3 = u32::from((hw2 >> 12) & 0x7);
        let imm2 = u32::from((hw2 >> 6) & 0x3);
        let sat_imm = u32::from(hw2 & 0x1f);
        let raw_shift = (imm3 << 2) | imm2;
        if sh && raw_shift == 0 {
            if (hw2 & 0x0010) != 0 {
                return false;
            }
            self.emit_sat16(ops, rn_vn, rd_vn, sat_imm & 0xf, is_unsigned);
            return true;
        }
        let val = self.u(7, 8);
        ops.push(PcodeInst {
            op: PcodeOp::IntSExt,
            output: Some(val),
            inputs: vec![rn_vn],
            target_space: None,
            user_op: None,
        });
        let shifted = if sh {
            let out = self.u(8, 8);
            ops.push(PcodeInst {
                op: PcodeOp::IntSRight,
                output: Some(out),
                inputs: vec![val, self.c(u64::from(raw_shift), 4)],
                target_space: None,
                user_op: None,
            });
            out
        } else if raw_shift != 0 {
            let out = self.u(8, 8);
            ops.push(PcodeInst {
                op: PcodeOp::IntLeft,
                output: Some(out),
                inputs: vec![val, self.c(u64::from(raw_shift), 4)],
                target_space: None,
                user_op: None,
            });
            out
        } else {
            val
        };
        let (lo, hi) = if is_unsigned {
            (0i64, (1i64 << sat_imm) - 1)
        } else {
            let bits = sat_imm + 1;
            (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1)
        };
        let (clamped, sat) = self.emit_clamp_i64(ops, shifted, lo, hi, 10);
        ops.push(PcodeInst {
            op: PcodeOp::SubPiece,
            output: Some(rd_vn),
            inputs: vec![clamped, self.c(0, 4)],
            target_space: None,
            user_op: None,
        });
        self.emit_sticky_q(ops, sat, 26);
        true
    }

    fn emit_qsat_arith(&self, ops: &mut Vec<PcodeInst>, hw1: u16, hw2: u16) -> bool {
        let rn = (hw1 & 0xf) as usize;
        let rd = ((hw2 >> 8) & 0xf) as usize;
        let op = (hw2 >> 4) & 0x3;
        let rm = (hw2 & 0xf) as usize;
        let (Some(rn_vn), Some(rm_vn), Some(rd_vn)) = (self.gpr[rn], self.gpr[rm], self.gpr[rd])
        else {
            return false;
        };
        let vn = self.u(7, 8);
        let vm = self.u(8, 8);
        ops.push(PcodeInst {
            op: PcodeOp::IntSExt,
            output: Some(vn),
            inputs: vec![rn_vn],
            target_space: None,
            user_op: None,
        });
        ops.push(PcodeInst {
            op: PcodeOp::IntSExt,
            output: Some(vm),
            inputs: vec![rm_vn],
            target_space: None,
            user_op: None,
        });
        let (rhs, sat_dbl) = if (op & 1) != 0 {
            let dbl = self.u(9, 8);
            ops.push(PcodeInst {
                op: PcodeOp::IntLeft,
                output: Some(dbl),
                inputs: vec![vn, self.c(1, 4)],
                target_space: None,
                user_op: None,
            });
            let (clamped, sat) =
                self.emit_clamp_i64(ops, dbl, i64::from(i32::MIN), i64::from(i32::MAX), 10);
            (clamped, Some(sat))
        } else {
            (vn, None)
        };
        let sum = self.u(27, 8);
        ops.push(PcodeInst {
            op: if (op & 2) != 0 {
                PcodeOp::IntSub
            } else {
                PcodeOp::IntAdd
            },
            output: Some(sum),
            inputs: vec![vm, rhs],
            target_space: None,
            user_op: None,
        });
        let (res, sat_op) =
            self.emit_clamp_i64(ops, sum, i64::from(i32::MIN), i64::from(i32::MAX), 28);
        ops.push(PcodeInst {
            op: PcodeOp::SubPiece,
            output: Some(rd_vn),
            inputs: vec![res, self.c(0, 4)],
            target_space: None,
            user_op: None,
        });
        let sat_any = if let Some(sd) = sat_dbl {
            let any = self.u(44, 1);
            ops.push(PcodeInst {
                op: PcodeOp::BoolOr,
                output: Some(any),
                inputs: vec![sd, sat_op],
                target_space: None,
                user_op: None,
            });
            any
        } else {
            sat_op
        };
        self.emit_sticky_q(ops, sat_any, 45);
        true
    }

    fn decode_thumb32(&self, d: &mut DecodedInst, hw1: u16, hw2: u16, entry_ctx: ContextState) {
        let packed = (u32::from(hw1) << 16) | u32::from(hw2);
        let top = hw1 >> 8;

        // Wide hints: `WFE.W`, `WFI.W`, `SEV.W`, `SEVL.W`.
        if hw1 == 0xf3af && (hw2 & 0xff00) == 0x8000 {
            match hw2 & 0xff {
                0x02 => {
                    self.rewrite_with_cm_op(d, entry_ctx, CM_OP_WFE, packed, 0);
                    return;
                }
                0x03 => {
                    self.rewrite_with_cm_op(d, entry_ctx, CM_OP_WFI, packed, 0);
                    return;
                }
                0x04 => {
                    self.rewrite_with_cm_op(d, entry_ctx, CM_OP_SEV, packed, 0);
                    return;
                }
                0x05 => {
                    self.rewrite_with_cm_op(d, entry_ctx, CM_OP_SEVL, packed, 0);
                    return;
                }
                _ => {}
            }
        }

        // `MRS Rd, SYSm` (T1): `0xf3ef 0x8xxx`.
        if hw1 == 0xf3ef && (hw2 & 0xf000) == 0x8000 {
            self.rewrite_with_cm_op(d, entry_ctx, CM_OP_MRS, packed, 0);
            return;
        }
        // `MSR SYSm, Rn` (T1): `0xf38n 0x80xx..0x8cxx` (bit 15 == 1, disjoint from `USAT`).
        if (hw1 & 0xfff0) == 0xf380 && (hw2 & 0xf300) == 0x8000 {
            self.rewrite_with_cm_op(d, entry_ctx, CM_OP_MSR, packed, 0);
            return;
        }

        // `USAT`/`SSAT` (T1) and `USAT16`/`SSAT16` (T1, `sh == 1 && raw_shift == 0 && hw2[4] == 0`):
        // fix 64-bit shift, `sat_imm + 1` on `SSAT`/`SSAT16`, dual-halfword lanes, and `ItCond`.
        if ((hw1 & 0xffd0) == 0xf300 || (hw1 & 0xffd0) == 0xf380) && (hw2 & 0x8020) == 0 {
            let sh = ((hw1 >> 5) & 1) != 0;
            let raw_shift = (((hw2 >> 12) & 0x7) << 2) | ((hw2 >> 6) & 0x3);
            if !(sh && raw_shift == 0 && (hw2 & 0x0010) != 0) {
                let is_unsigned = (hw1 & 0x0080) != 0;
                d.ops.clear();
                if !self.emit_usat_ssat(&mut d.ops, hw1, hw2, is_unsigned) {
                    d.ops
                        .push(self.callother_op(CM_OP_USAT_SSAT, packed, u64::from(is_unsigned)));
                }
                self.prepend_missing_it_guard(d, entry_ctx);
                return;
            }
        }

        // `QADD` / `QDADD` / `QSUB` / `QDSUB` (T1): fix 32-bit pre-saturation wrapping.
        if (hw1 & 0xfff0) == 0xfa80 && (hw2 & 0xf0c0) == 0xf080 {
            let keep = self.leading_it_prefix_len(d, entry_ctx);
            d.ops.truncate(keep);
            if !self.emit_qsat_arith(&mut d.ops, hw1, hw2) {
                d.ops.push(self.callother_op(CM_OP_QSAT_ARITH, packed, 0));
            }
            return;
        }

        // Exclusive loads/stores and store-release (`0xe84x`, `0xe85x`, `0xe8cx`, `0xe8dx`).
        if top == 0xe8
            && let Some(ex) = classify_thumb32_exclusive(hw1, hw2)
        {
            let kind = match ex.is_store {
                ExclusiveKind::Load => CM_OP_LDREX,
                ExclusiveKind::Store => CM_OP_STREX,
                ExclusiveKind::StoreRelease => {
                    d.ops
                        .push(self.callother_op(CM_OP_INV_EXCL, packed, u64::from(ex.rn)));
                    return;
                }
            };
            self.rewrite_with_cm_op(d, entry_ctx, kind, packed, ex.extra);
            return;
        }

        // VFP / FPv5 instructions (`0xec..`, `0xed..`, `0xee..`, `0xef..`, `0xfe..`).
        if is_vfp_thumb32(hw1, hw2) {
            if is_vcvt_f32_to_i32(hw1, hw2) {
                if (hw1 & 0xffbe) == 0xeebc && (hw2 & 0x0f50) == 0x0a40 && ((hw2 >> 7) & 1) != 0 {
                    let sd = ((((hw2 >> 12) & 0xf) << 1) | ((hw1 >> 6) & 1)) as usize;
                    let sm = (((hw2 & 0xf) << 1) | ((hw2 >> 5) & 1)) as usize;
                    if let (Some(sd_vn), Some(sm_vn)) = (self.s_regs[sd], self.s_regs[sm]) {
                        let uid = if (hw1 & 1) != 0 {
                            self.vcvt_s_uid
                        } else {
                            self.vcvt_u_uid
                        };
                        let keep = self.leading_it_prefix_len(d, entry_ctx);
                        d.ops.truncate(keep);
                        d.ops.push(PcodeInst {
                            op: PcodeOp::CallOther,
                            output: Some(sd_vn),
                            inputs: vec![self.c(u64::from(uid.0), 4), sm_vn, self.c(3, 4)],
                            target_space: None,
                            user_op: Some(uid),
                        });
                    } else {
                        self.rewrite_with_cm_op(d, entry_ctx, CM_OP_VCVT_F32_TO_I32, packed, 0);
                    }
                } else {
                    self.rewrite_with_cm_op(d, entry_ctx, CM_OP_VCVT_F32_TO_I32, packed, 0);
                }
            } else if is_vcmp_f(hw1, hw2) && !has_relative_branch_to_end(d, self.const_space) {
                self.patch_vcmp_nan_carry(d);
            }
            if !has_relative_branch_to_end(d, self.const_space) {
                self.append_fpca_mark(d);
            }
            return;
        }

        // Ghidra 12.2 omits `CY = shift_carry` on 6 wide Thumb-2 logical-S forms.
        if is_thumb32_logical_s(hw1, hw2) {
            self.patch_missing_shift_carry(d);
        }
    }
}

impl Decoder for CortexMSysDecoder {
    fn isa_info(&self) -> &IsaInfo {
        &self.isa
    }

    fn spec_digest(&self) -> [u8; 32] {
        self.digest
    }

    fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        let mut d = self.inner.decode(addr, bytes, ctx)?;
        if !self.is_thumb(ctx) || bytes.len() < 2 {
            return Ok(d);
        }
        let hw1 = u16::from_le_bytes([bytes[0], bytes[1]]);
        if (hw1 >> 11) >= THUMB32_PREFIX_MIN && bytes.len() >= 4 && d.len == 4 {
            let hw2 = u16::from_le_bytes([bytes[2], bytes[3]]);
            self.decode_thumb32(&mut d, hw1, hw2, ctx);
        } else if d.len == 2 {
            self.decode_thumb16(&mut d, hw1, ctx);
        }
        self.append_stack_limit_guard(&mut d);
        Ok(d)
    }
}

fn ensure_userop(isa: &mut IsaInfo, name: &str) -> UserOpId {
    let idx = isa
        .user_ops
        .iter()
        .position(|existing| existing == name)
        .unwrap_or_else(|| {
            let next = isa.user_ops.len();
            isa.user_ops.push(name.to_string());
            next
        });
    UserOpId(idx as u32)
}

fn has_relative_branch_to_end(d: &DecodedInst, const_space: AddressSpaceId) -> bool {
    let orig_len = d.ops.len() as i64;
    for (idx, op) in d.ops.iter().enumerate() {
        if matches!(op.op, PcodeOp::Branch | PcodeOp::CBranch)
            && let Some(target) = op.inputs.first()
            && target.space == const_space
        {
            let rel = target.offset as i64;
            if (idx as i64).wrapping_add(rel) >= orig_len {
                return true;
            }
        }
    }
    false
}

const fn is_thumb32_logical_s(hw1: u16, hw2: u16) -> bool {
    if (hw2 & 0x8000) != 0 || (hw1 & 0x0010) == 0 {
        return false;
    }
    let op = (hw1 >> 5) & 0xf;
    let is_mod_imm = (hw1 & 0xfa00) == 0xf000;
    let is_shifted_reg = (hw1 & 0xfe00) == 0xea00;
    (is_mod_imm || is_shifted_reg) && op <= 4
}

#[derive(Clone, Copy)]
enum ExclusiveKind {
    Load,
    Store,
    StoreRelease,
}

#[derive(Clone, Copy)]
struct ExclusiveInfo {
    is_store: ExclusiveKind,
    rn: u8,
    extra: u64,
}

const fn classify_thumb32_exclusive(hw1: u16, hw2: u16) -> Option<ExclusiveInfo> {
    let rn = (hw1 & 0xf) as u8;
    let rn64 = rn as u64;
    let hi = hw1 >> 4;
    let op2 = (hw2 >> 4) & 0xf;
    match hi {
        // `LDREX Rt, [Rn, #imm8*4]`
        0xe85 if (hw2 & 0x0f00) == 0x0f00 => {
            let imm8 = (hw2 & 0xff) as u64;
            let rt = ((hw2 >> 12) & 0xf) as u64;
            Some(ExclusiveInfo {
                is_store: ExclusiveKind::Load,
                rn,
                extra: 4 | (rn64 << 4) | (rt << 8) | ((imm8 << 2) << 16),
            })
        }
        // `STREX Rd, Rt, [Rn, #imm8*4]`
        0xe84 => {
            let imm8 = (hw2 & 0xff) as u64;
            let rt = ((hw2 >> 12) & 0xf) as u64;
            let rd = ((hw2 >> 8) & 0xf) as u64;
            Some(ExclusiveInfo {
                is_store: ExclusiveKind::Store,
                rn,
                extra: 4 | (rn64 << 4) | (rt << 8) | (rd << 12) | ((imm8 << 2) << 16),
            })
        }
        // `LDREXB`/`LDREXH`/`LDAEXB`/`LDAEXH`/`LDAEX`
        0xe8d if (hw2 & 0x0f0f) == 0x0f0f => {
            let width = match op2 {
                0x4 | 0xc => 1u64,
                0x5 | 0xd => 2u64,
                0xe => 4u64,
                _ => return None,
            };
            let rt = ((hw2 >> 12) & 0xf) as u64;
            Some(ExclusiveInfo {
                is_store: ExclusiveKind::Load,
                rn,
                extra: width | (rn64 << 4) | (rt << 8),
            })
        }
        // `STREXB`/`STREXH`/`STLEXB`/`STLEXH`/`STLEX` and `STLB`/`STLH`/`STL`
        0xe8c if (hw2 & 0x0f00) == 0x0f00 => {
            if matches!(op2, 0x8..=0xa) && (hw2 & 0xf) == 0xf {
                return Some(ExclusiveInfo {
                    is_store: ExclusiveKind::StoreRelease,
                    rn,
                    extra: 0,
                });
            }
            let width = match op2 {
                0x4 | 0xc => 1u64,
                0x5 | 0xd => 2u64,
                0xe => 4u64,
                _ => return None,
            };
            let rt = ((hw2 >> 12) & 0xf) as u64;
            let rd = (hw2 & 0xf) as u64;
            Some(ExclusiveInfo {
                is_store: ExclusiveKind::Store,
                rn,
                extra: width | (rn64 << 4) | (rt << 8) | (rd << 12),
            })
        }
        _ => None,
    }
}

const fn is_vfp_thumb32(hw1: u16, hw2: u16) -> bool {
    let cp = (hw2 >> 8) & 0xf;
    if cp != 0xa && cp != 0xb {
        return false;
    }
    matches!(hw1 >> 8, 0xec..=0xef | 0xfc..=0xff)
}

const fn is_vcmp_f(hw1: u16, hw2: u16) -> bool {
    let is_reg = (hw1 & 0xffbf) == 0xeeb4 && (hw2 & 0x0e50) == 0x0a40;
    let is_zero = (hw1 & 0xffbf) == 0xeeb5 && (hw2 & 0x0e7f) == 0x0a40;
    is_reg || is_zero
}

const fn is_vcvt_f32_to_i32(hw1: u16, hw2: u16) -> bool {
    let std_cvt = (hw1 & 0xffbe) == 0xeebc && (hw2 & 0x0f50) == 0x0a40;
    let dir_cvt = (hw1 & 0xffbc) == 0xfebc && (hw2 & 0x0f50) == 0x0a40;
    std_cvt || dir_cvt
}

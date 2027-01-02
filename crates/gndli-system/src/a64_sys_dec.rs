//! Clean-room AArch64 [`Decoder`] wrapper appending a lightweight synthetic `CALLOTHER`
//! to `MSR DAIFClr` / `MSR DAIF` (so [`crate::Chip`] can run at full JIT speed while a GIC
//! IRQ is pending and masked, exiting only when `DAIF.I` is actually cleared) and to
//! `MSR CPACR_EL1` / `MSR CPTR_EL2` (for lazy `FPEN`/`TFP` trap tracking).
//!
//! Non-matching instructions (>99.9% of execution) pass through untouched and remain fully
//! eligible for decode caching and JIT compilation.

#![forbid(unsafe_code)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use gndli_core::{Address, AddressSpaceId, ArchId, Endianness, FastSet, Varnode, new_fast_set};
use gndli_emu::UserOpContext;
use gndli_sleigh::{
    ContextState, DecodedInst, Decoder, ExecutionFidelity, IsaInfo, PcodeInst, PcodeOp,
    SleighError, UserOpId,
};

use crate::priv_guard::PrivGuard;
use crate::priv_tables::is_explicit_a64_priv_reg;

/// Synthetic userop emitted after an AArch64 instruction modifies `DAIF`.
pub(crate) const A64_DAIF_WR_USEROP_NAME: &str = "__gndli_a64_daif_wr";

/// Synthetic userop emitted after an AArch64 instruction modifies `CPACR_EL1`, `CPTR_EL2`, or `HCR_EL2`.
pub(crate) const A64_FP_CTL_WR_USEROP_NAME: &str = "__gndli_a64_fp_ctl_wr";

/// Synthetic userop prepended to AArch64 FP/SIMD instructions when wrapped by `Aarch64SysDecoder`.
pub(crate) const A64_FP_CHECK_USEROP_NAME: &str = "__gndli_a64_fp_check";

/// Synthetic userop prepended to `MRS Xt, NZCV` to pack `NG`/`ZR`/`CY`/`OV` into `nzcv`.
pub(crate) const A64_NZCV_RD_USEROP_NAME: &str = "__gndli_a64_nzcv_rd";

/// Synthetic userop appended to `MSR NZCV, Xt` to unpack `nzcv` into `NG`/`ZR`/`CY`/`OV`.
pub(crate) const A64_NZCV_WR_USEROP_NAME: &str = "__gndli_a64_nzcv_wr";

/// Synthetic userop prepended to EL3 (`op1 == 6`) `MRS`/`MSR` to trap below EL3 as `EC = 0x00`.
pub(crate) const A64_EL3_SYS_CHECK_USEROP_NAME: &str = "__gndli_a64_el3_sys_check";

/// Synthetic userop appended to AArch64 paging/timer `MSR`s so `ISB` skips redundant host exits.
pub(crate) const A64_SYNC_DIRTY_USEROP_NAME: &str = "__gndli_a64_sync_dirty";

/// Synthetic userop prepended to privileged AArch64 instructions so non-privileged blocks stay on JIT.
pub(crate) const A64_PRIV_CHECK_USEROP_NAME: &str = "__gndli_a64_priv_check";

const PRIV_META_TVM_BIT: u64 = 1 << 16;
const PRIV_META_TRVM_BIT: u64 = 1 << 17;
const PRIV_META_UNDEF_EL3_BIT: u64 = 1 << 18;

/// Thin [`Decoder`] adapter intercepting AArch64 `DAIF`, `NZCV`, `CPACR_EL1`/`CPTR_EL2`, and EL3
/// system-register access instructions.
pub struct Aarch64SysDecoder {
    inner: Arc<dyn Decoder>,
    isa: IsaInfo,
    digest: [u8; 32],
    allow_impdef_op1_6: bool,
    daif_uid: UserOpId,
    fp_ctl_uid: UserOpId,
    fp_chk_uid: UserOpId,
    nzcv_rd_uid: UserOpId,
    nzcv_wr_uid: UserOpId,
    el3_sys_uid: UserOpId,
    sync_dirty_uid: UserOpId,
    priv_chk_uid: UserOpId,
    const_space: AddressSpaceId,
    daif_vn: Option<Varnode>,
    cpacr_vn: Option<Varnode>,
    cptr_vn: Option<Varnode>,
    hcr_vn: Option<Varnode>,
    /// Exact `(offset, size)` register varnodes whose first-matching name is an explicit EL1+
    /// system register, precomputed so per-instruction decode never allocates lowercase names.
    priv_reg_vns: FastSet<(u64, u32)>,
}

impl Aarch64SysDecoder {
    /// Wrap `inner` when its architecture is little-endian AArch64; otherwise return unchanged.
    #[must_use]
    pub fn wrap(inner: Arc<dyn Decoder>) -> Arc<dyn Decoder> {
        Self::wrap_with_impdef_op1_6(inner, false)
    }

    /// Wrap `inner` with optional passthrough for `IMPLEMENTATION DEFINED` `op1 == 6` system
    /// registers (`CRn` in `{11, 15}`, e.g. `S3_6_C15_*`), which some SoCs allow below `EL3`.
    #[must_use]
    pub fn wrap_with_impdef_op1_6(
        inner: Arc<dyn Decoder>,
        allow_impdef_op1_6: bool,
    ) -> Arc<dyn Decoder> {
        let base_isa = inner.isa_info();
        if base_isa.arch != ArchId::Aarch64 || base_isa.endian != Endianness::Little {
            return inner;
        }
        let mut isa = base_isa.clone();
        let daif_uid = intern_userop(&mut isa, A64_DAIF_WR_USEROP_NAME);
        let fp_ctl_uid = intern_userop(&mut isa, A64_FP_CTL_WR_USEROP_NAME);
        let fp_chk_uid = intern_userop(&mut isa, A64_FP_CHECK_USEROP_NAME);
        let nzcv_rd_uid = intern_userop(&mut isa, A64_NZCV_RD_USEROP_NAME);
        let nzcv_wr_uid = intern_userop(&mut isa, A64_NZCV_WR_USEROP_NAME);
        let el3_sys_uid = intern_userop(&mut isa, A64_EL3_SYS_CHECK_USEROP_NAME);
        let sync_dirty_uid = intern_userop(&mut isa, A64_SYNC_DIRTY_USEROP_NAME);
        let priv_chk_uid = intern_userop(&mut isa, A64_PRIV_CHECK_USEROP_NAME);
        let const_space = isa.const_space;
        let daif_vn = isa.registers.varnode_by_name("daif");
        let cpacr_vn = isa.registers.varnode_by_name("cpacr_el1");
        let cptr_vn = isa.registers.varnode_by_name("cptr_el2");
        let hcr_vn = isa.registers.varnode_by_name("hcr_el2");
        let priv_reg_vns = explicit_a64_priv_reg_vns(&isa);
        let mut h = blake3::Hasher::new();
        h.update(b"gndli-a64-sys-dec-v7\0");
        h.update(&[u8::from(allow_impdef_op1_6)]);
        h.update(&inner.spec_digest());
        let digest = *h.finalize().as_bytes();
        Arc::new(Self {
            inner,
            isa,
            digest,
            allow_impdef_op1_6,
            daif_uid,
            fp_ctl_uid,
            fp_chk_uid,
            nzcv_rd_uid,
            nzcv_wr_uid,
            el3_sys_uid,
            sync_dirty_uid,
            priv_chk_uid,
            const_space,
            daif_vn,
            cpacr_vn,
            cptr_vn,
            hcr_vn,
            priv_reg_vns,
        })
    }

    fn append_callother(&self, d: &mut DecodedInst, uid: UserOpId, word: u32) {
        let orig_len = d.ops.len() as i64;
        for (idx, op) in d.ops.iter().enumerate() {
            if matches!(op.op, PcodeOp::Branch | PcodeOp::CBranch)
                && let Some(target) = op.inputs.first()
                && target.space == self.const_space
                && (idx as i64).wrapping_add(target.offset as i64) == orig_len
            {
                return;
            }
        }
        d.ops.push(PcodeInst {
            op: PcodeOp::CallOther,
            output: None,
            inputs: vec![
                Varnode {
                    space: self.const_space,
                    offset: u64::from(uid.0),
                    size: 4,
                },
                Varnode {
                    space: self.const_space,
                    offset: u64::from(word),
                    size: 4,
                },
            ],
            target_space: None,
            user_op: None,
        });
    }
    fn prepend_priv_check(&self, d: &mut DecodedInst, meta: u64) {
        d.ops.insert(
            0,
            PcodeInst {
                op: PcodeOp::CallOther,
                output: None,
                inputs: vec![
                    Varnode {
                        space: self.const_space,
                        offset: u64::from(self.priv_chk_uid.0),
                        size: 4,
                    },
                    Varnode {
                        space: self.const_space,
                        offset: meta,
                        size: 8,
                    },
                ],
                target_space: None,
                user_op: None,
            },
        );
    }
}

fn has_a64_priv_mnemonic(mnemonic: &str) -> bool {
    let m = mnemonic.trim();
    if m.is_empty() {
        return false;
    }
    m.eq_ignore_ascii_case("eret")
        || m.eq_ignore_ascii_case("eretaa")
        || m.eq_ignore_ascii_case("eretab")
        || m.eq_ignore_ascii_case("smc")
        || m.eq_ignore_ascii_case("hvc")
        || m.eq_ignore_ascii_case("wfi")
        || m.eq_ignore_ascii_case("wfe")
        || m.eq_ignore_ascii_case("sys")
        || m.eq_ignore_ascii_case("sysl")
        || m.eq_ignore_ascii_case("at")
        || m.eq_ignore_ascii_case("tlbi")
        || m.eq_ignore_ascii_case("ic")
        || m.eq_ignore_ascii_case("dc")
        || m.eq_ignore_ascii_case("msr")
        || m.eq_ignore_ascii_case("mrs")
}

/// Collect every exact register varnode whose first-matching [`IsaInfo`] register name (as
/// returned by `registers.exact`) is an explicit AArch64 EL1+ system register.
fn explicit_a64_priv_reg_vns(isa: &IsaInfo) -> FastSet<(u64, u32)> {
    let mut set = new_fast_set();
    for def in isa.registers.all() {
        if let Some(first) = isa.registers.exact_at(def.offset, def.size)
            && is_explicit_a64_priv_reg(&first.name.to_ascii_lowercase())
        {
            let _new = set.insert((def.offset, def.size));
        }
    }
    set
}

fn has_explicit_a64_priv_reg(
    reg_space: AddressSpaceId,
    priv_regs: &FastSet<(u64, u32)>,
    d: &DecodedInst,
) -> bool {
    if priv_regs.is_empty() {
        return false;
    }
    let is_priv = |vn: &Varnode| {
        vn.space == reg_space && vn.size != 0 && priv_regs.contains(&(vn.offset, vn.size))
    };
    d.ops
        .iter()
        .any(|inst| inst.output.as_ref().is_some_and(is_priv) || inst.inputs.iter().any(is_priv))
}

fn min_allowed_el(isa: &IsaInfo, d: &DecodedInst, allow_el0_cnt: bool) -> u8 {
    let guard = PrivGuard {
        allow_el0_cnt,
        ..PrivGuard::new()
    };
    for el in 0..=3u8 {
        if guard.check_decoded(isa, el, d).is_ok() {
            return el;
        }
    }
    4
}

fn a64_priv_check_meta(
    isa: &IsaInfo,
    priv_regs: &FastSet<(u64, u32)>,
    d: &DecodedInst,
) -> Option<u64> {
    if !has_a64_priv_mnemonic(&d.mnemonic)
        && !has_explicit_a64_priv_reg(isa.registers.register_space(), priv_regs, d)
    {
        return None;
    }
    let min_no_cnt = min_allowed_el(isa, d, false);
    let min_with_cnt = min_allowed_el(isa, d, true);
    let tvm = PrivGuard {
        trap_tvm: true,
        ..PrivGuard::new()
    }
    .check_decoded(isa, 1, d)
    .is_err();
    let trvm = PrivGuard {
        trap_trvm: true,
        ..PrivGuard::new()
    }
    .check_decoded(isa, 1, d)
    .is_err();
    let undef_el3 = PrivGuard::new().check_decoded(isa, 3, d).is_err();
    if min_no_cnt == 0 && !tvm && !trvm && !undef_el3 {
        return None;
    }
    let mut meta = u64::from(min_no_cnt) | (u64::from(min_with_cnt) << 8);
    if tvm {
        meta |= PRIV_META_TVM_BIT;
    }
    if trvm {
        meta |= PRIV_META_TRVM_BIT;
    }
    if undef_el3 {
        meta |= PRIV_META_UNDEF_EL3_BIT;
    }
    Some(meta)
}

/// Evaluate packed [`A64_PRIV_CHECK_USEROP_NAME`] metadata against the active [`PrivGuard`].
#[inline]
#[must_use]
pub(crate) const fn a64_priv_meta_violates(meta: u64, guard: PrivGuard, priv_lvl: u8) -> bool {
    if !guard.enabled {
        return false;
    }
    let req = if guard.allow_el0_cnt {
        ((meta >> 8) & 0xff) as u8
    } else {
        (meta & 0xff) as u8
    };
    if priv_lvl < req {
        return true;
    }
    if priv_lvl == 1 {
        if guard.trap_tvm && (meta & PRIV_META_TVM_BIT) != 0 {
            return true;
        }
        if guard.trap_trvm && (meta & PRIV_META_TRVM_BIT) != 0 {
            return true;
        }
    }
    priv_lvl == 3 && (meta & PRIV_META_UNDEF_EL3_BIT) != 0
}

fn intern_userop(isa: &mut IsaInfo, name: &str) -> UserOpId {
    let idx = isa
        .user_ops
        .iter()
        .position(|n| n == name)
        .unwrap_or_else(|| {
            let next = isa.user_ops.len();
            isa.user_ops.push(name.to_string());
            next
        });
    UserOpId(idx as u32)
}

fn writes_varnode(d: &DecodedInst, vn: Varnode) -> bool {
    let end = vn.offset.saturating_add(u64::from(vn.size));
    d.ops.iter().any(|op| {
        op.output.is_some_and(|out| {
            out.space == vn.space
                && out.offset < end
                && out.offset.saturating_add(u64::from(out.size)) > vn.offset
        })
    })
}

/// Pack the separate AArch64 `NG`/`ZR`/`CY`/`OV` flag registers into the architectural `nzcv`
/// register slot (`bits [31:28]`) immediately prior to `MRS Xt, NZCV`.
pub(crate) fn sync_a64_nzcv_read(ctx: &mut UserOpContext<'_>) {
    let flag = |name: &str| {
        ctx.cpu
            .get_reg(ctx.isa, name)
            .map_or(0u64, |v| (v as u64) & 1)
    };
    let packed = (flag("NG") << 31) | (flag("ZR") << 30) | (flag("CY") << 29) | (flag("OV") << 28);
    if ctx.isa.registers.by_name("nzcv").is_some() {
        let _w = ctx.cpu.set_reg(ctx.isa, "nzcv", u128::from(packed));
    }
}

/// Unpack the architectural `nzcv` register slot (`bits [31:28]`) into AArch64 `NG`/`ZR`/`CY`/`OV`
/// immediately after `MSR NZCV, Xt`.
pub(crate) fn sync_a64_nzcv_write(ctx: &mut UserOpContext<'_>) {
    let val = ctx.cpu.get_reg(ctx.isa, "nzcv").map_or(0u64, |v| v as u64);
    for (name, shift) in [("NG", 31u32), ("ZR", 30), ("CY", 29), ("OV", 28)] {
        if ctx.isa.registers.by_name(name).is_some() {
            let _w = ctx
                .cpu
                .set_reg(ctx.isa, name, u128::from((val >> shift) & 1));
        }
    }
}

/// Outcome returned by [`try_handle_a64_sys_hook`] for synthetic AArch64 hooks and `ISB`.
pub(crate) enum A64SysHookAction {
    Continue,
    Und,
    SyncPaging,
}

/// Handle `Aarch64SysDecoder` synthetic hooks (`NZCV`, EL3 sysreg trap, `sync_dirty`) and
/// `InstructionSynchronizationBarrier` (skipping redundant host exits when no paging/timer/ICC
/// register was written since the last sync).
pub(crate) fn try_handle_a64_sys_hook(
    name: &str,
    priv_lvl: u8,
    auto_sync_paging: bool,
    has_a64_sync_hook: bool,
    a64_sync_dirty: &AtomicBool,
    ctx: &mut UserOpContext<'_>,
) -> Option<A64SysHookAction> {
    match name {
        n if n == A64_NZCV_RD_USEROP_NAME => {
            sync_a64_nzcv_read(ctx);
            Some(A64SysHookAction::Continue)
        }
        n if n == A64_NZCV_WR_USEROP_NAME => {
            sync_a64_nzcv_write(ctx);
            Some(A64SysHookAction::Continue)
        }
        n if n == A64_SYNC_DIRTY_USEROP_NAME => {
            a64_sync_dirty.store(true, Ordering::Release);
            Some(A64SysHookAction::Continue)
        }
        n if n == A64_EL3_SYS_CHECK_USEROP_NAME => Some(if auto_sync_paging && priv_lvl < 3 {
            A64SysHookAction::Und
        } else {
            A64SysHookAction::Continue
        }),
        "InstructionSynchronizationBarrier" if auto_sync_paging => {
            ctx.fidelity.record(name, ExecutionFidelity::Architectural);
            let skip = matches!(ctx.isa.arch, ArchId::Arm | ArchId::Thumb)
                || (ctx.isa.arch == ArchId::Aarch64
                    && has_a64_sync_hook
                    && !a64_sync_dirty.swap(false, Ordering::AcqRel));
            Some(if skip {
                A64SysHookAction::Continue
            } else {
                A64SysHookAction::SyncPaging
            })
        }
        _ => None,
    }
}

/// Return `true` when `word` is an `MSR` writing an AArch64 paging, timer, or VM-control register
/// that must be flushed to the translator/timer on the next `ISB`.
#[inline]
#[must_use]
const fn is_a64_sync_msr(word: u32) -> bool {
    if (word & 0xffff_f0ff) == 0xd500_409f {
        return true; // MSR PAN, #imm
    }
    matches!(
        word & 0xffff_ffe0,
        0xd518_1000 // SCTLR_EL1
            | 0xd51c_1000 // SCTLR_EL2
            | 0xd518_2000 // TTBR0_EL1
            | 0xd518_2020 // TTBR1_EL1
            | 0xd518_2040 // TCR_EL1
            | 0xd51c_2000 // TTBR0_EL2
            | 0xd51c_2040 // TCR_EL2
            | 0xd51c_2100 // VTTBR_EL2
            | 0xd51c_2140 // VTCR_EL2
            | 0xd518_4260 // PAN
            | 0xd518_a200 // MAIR_EL1
            | 0xd51c_a200 // MAIR_EL2
            | 0xd518_d020 // CONTEXTIDR_EL1
            | 0xd51b_e200 // CNTP_TVAL_EL0
            | 0xd51b_e220 // CNTP_CTL_EL0
            | 0xd51b_e240 // CNTP_CVAL_EL0
            | 0xd51b_e300 // CNTV_TVAL_EL0
            | 0xd51b_e320 // CNTV_CTL_EL0
            | 0xd51b_e340 // CNTV_CVAL_EL0
            | 0xd51c_e060 // CNTVOFF_EL2
    )
}

/// Return `true` when `word` is an A64 Floating-Point, Advanced SIMD, or `FPCR`/`FPSR`
/// `MRS`/`MSR` instruction subject to `CPACR_EL1.FPEN` / `CPTR_EL2.TFP` trapping.
#[inline]
#[must_use]
pub(crate) const fn is_a64_fp_or_simd_word(word: u32) -> bool {
    // Data Processing — Scalar/Vector Floating-Point and Advanced SIMD (op0 = x111).
    if ((word >> 25) & 0b0111) == 0b0111 {
        return true;
    }
    // Load/Store SIMD&FP register (literal, pair, unscaled/imm/reg).
    if (word & 0x3f00_0000) == 0x1c00_0000
        || (word & 0x3c00_0000) == 0x2c00_0000
        || (word & 0x3c00_0000) == 0x3c00_0000
    {
        return true;
    }
    // Advanced SIMD load/store single/multiple structures (bit31=0, bits[29:25]=00110).
    if (word & 0xbe00_0000) == 0x0c00_0000 {
        return true;
    }
    // MRS/MSR FPCR (3,3,4,4,0) and FPSR (3,3,4,4,1).
    (word & 0xffdf_ffc0) == 0xd51b_4400
}

impl Decoder for Aarch64SysDecoder {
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
        if bytes.len() < 4 || d.len != 4 {
            return Ok(d);
        }
        let word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let is_op0_3 = ((word >> 19) & 1) == 1;
        let crn = (word >> 12) & 0xf;
        let skip_impdef = self.allow_impdef_op1_6 && is_op0_3 && (crn == 11 || crn == 15);
        let priv_meta = if skip_impdef {
            None
        } else {
            a64_priv_check_meta(&self.isa, &self.priv_reg_vns, &d)
        };
        if is_a64_fp_or_simd_word(word) {
            d.ops.insert(
                0,
                PcodeInst {
                    op: PcodeOp::CallOther,
                    output: None,
                    inputs: vec![Varnode {
                        space: self.const_space,
                        offset: u64::from(self.fp_chk_uid.0),
                        size: 4,
                    }],
                    target_space: None,
                    user_op: None,
                },
            );
            if let Some(meta) = priv_meta {
                self.prepend_priv_check(&mut d, meta);
            }
            return Ok(d);
        }
        // EL3-only MRS/MSR (`op0` in {2, 3}, `op1 == 6`): trap as EC=0x00 below EL3 unless
        // `allow_impdef_op1_6` is enabled and `op0 == 3` with IMPDEF `CRn` (`11` or `15`).
        if (word & 0xffd7_0000) == 0xd516_0000 && !skip_impdef {
            d.ops.insert(
                0,
                PcodeInst {
                    op: PcodeOp::CallOther,
                    output: None,
                    inputs: vec![Varnode {
                        space: self.const_space,
                        offset: u64::from(self.el3_sys_uid.0),
                        size: 4,
                    }],
                    target_space: None,
                    user_op: None,
                },
            );
            if let Some(meta) = priv_meta {
                self.prepend_priv_check(&mut d, meta);
            }
            return Ok(d);
        }
        // MRS Xt, NZCV (`0xd53b_4200 | Rt`): synchronize NZCV from separate NG/ZR/CY/OV flags.
        if (word & 0xffff_ffe0) == 0xd53b_4200 {
            d.ops.insert(
                0,
                PcodeInst {
                    op: PcodeOp::CallOther,
                    output: None,
                    inputs: vec![Varnode {
                        space: self.const_space,
                        offset: u64::from(self.nzcv_rd_uid.0),
                        size: 4,
                    }],
                    target_space: None,
                    user_op: None,
                },
            );
            if let Some(meta) = priv_meta {
                self.prepend_priv_check(&mut d, meta);
            }
            return Ok(d);
        }
        // MSR NZCV, Xt (`0xd51b_4200 | Rt`): unpack NZCV into NG/ZR/CY/OV flags after write.
        if (word & 0xffff_ffe0) == 0xd51b_4200 {
            self.append_callother(&mut d, self.nzcv_wr_uid, word);
            if let Some(meta) = priv_meta {
                self.prepend_priv_check(&mut d, meta);
            }
            return Ok(d);
        }
        // MSR DAIFClr, #imm4 (0xd503_40ff | (imm4 << 8)) or MSR DAIF, Xt (0xd51b_4220 | Rt).
        let is_daif_wr = (word & 0xffff_f0ff) == 0xd503_40ff
            || (word & 0xffff_ffe0) == 0xd51b_4220
            || self.daif_vn.is_some_and(|vn| writes_varnode(&d, vn));
        if is_daif_wr {
            self.append_callother(&mut d, self.daif_uid, word);
        }
        // MSR CPACR_EL1 (0xd518_1040 | Rt), CPTR_EL2 (0xd51c_1140 | Rt), or HCR_EL2 (0xd51c_1100 | Rt).
        let is_fp_ctl_wr = (word & 0xffff_ffe0) == 0xd518_1040
            || (word & 0xffff_ffe0) == 0xd51c_1140
            || (word & 0xffff_ffe0) == 0xd51c_1100
            || self.cpacr_vn.is_some_and(|vn| writes_varnode(&d, vn))
            || self.cptr_vn.is_some_and(|vn| writes_varnode(&d, vn))
            || self.hcr_vn.is_some_and(|vn| writes_varnode(&d, vn));
        if is_fp_ctl_wr {
            self.append_callother(&mut d, self.fp_ctl_uid, word);
        }
        if is_a64_sync_msr(word) {
            self.append_callother(&mut d, self.sync_dirty_uid, word);
        }
        if let Some(meta) = priv_meta {
            self.prepend_priv_check(&mut d, meta);
        }
        Ok(d)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a64_sys_dec_masks_and_sync_msr_classification() {
        // EL3-only MRS/MSR (op0 in {2,3}, op1 == 6).
        assert_eq!(0xd53e_1000u32 & 0xffd7_0000, 0xd516_0000); // mrs x0, sctlr_el3
        assert_eq!(0xd51e_1000u32 & 0xffd7_0000, 0xd516_0000); // msr sctlr_el3, x0
        assert_ne!(0xd538_1000u32 & 0xffd7_0000, 0xd516_0000); // mrs x0, sctlr_el1
        assert_ne!(0xd53b_e040u32 & 0xffd7_0000, 0xd516_0000); // mrs x0, cntvct_el0
        assert_ne!(0xd503_3fdfu32 & 0xffd7_0000, 0xd516_0000); // isb

        // NZCV MRS/MSR.
        assert_eq!(0xd53b_4201u32 & 0xffff_ffe0, 0xd53b_4200); // mrs x1, nzcv
        assert_eq!(0xd51b_4201u32 & 0xffff_ffe0, 0xd51b_4200); // msr nzcv, x1
        assert!(!is_a64_fp_or_simd_word(0xd53b_4201));
        assert!(!is_a64_fp_or_simd_word(0xd53e_1000));

        // Paging/timer MSRs mark sync dirty; reads and NOPs do not.
        for word in [
            0xd518_1001, // msr sctlr_el1, x1
            0xd518_2002, // msr ttbr0_el1, x2
            0xd51b_e221, // msr cntp_ctl_el0, x1
            0xd51b_e341, // msr cntv_cval_el0, x1
            0xd51c_2103, // msr vttbr_el2, x3
        ] {
            assert!(is_a64_sync_msr(word), "expected sync MSR for {word:#010x}");
        }
        assert!(!is_a64_sync_msr(0xd53b_e040)); // mrs x0, cntvct_el0
        assert!(!is_a64_sync_msr(0xd503_201f)); // nop
    }
}

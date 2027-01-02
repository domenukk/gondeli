// SPDX-License-Identifier: MIT OR Apache-2.0
//! Direct in-JIT fast paths for hot kernel system registers, privilege-check capability guards,
//! and deterministic timers (`CNTVCT_EL0`, `CNTPCT_EL0`, `CNTFRQ_EL0`, `TPIDR*`, `SP_EL0`,
//! `CurrentEL`, `MPIDR_EL1`, `DAIF`, RISC-V `rdtime`/`rdcycle`/`rdinstret`/`sscratch`/
//! `mscratch`/`stvec`/`sepc`, `x86_64` `rdtsc`/`rdtscp`/`FS_BASE`/`GS_BASE`, ARM32 `MRC p15`
//! `TPIDR*`/`MPIDR`/`CNTFRQ`).
//!
//! Pure P-Code/metadata analysis (`#![forbid(unsafe_code)]`-compatible, `wasm32`-clean).
//! Never bypasses `INTERCEPT_CALLOTHER` or active privilege/EL traps.

use gndli_core::{AddressSpaceId, ArchId, Endianness, Varnode};
use gndli_sleigh::{IsaInfo, PcodeInst, PcodeOp, UserOpId};

use crate::pcode_opt::{
    FastSysregKind, LowerPolicy, OptDest, OptOp, OptOperand, UniqueComponent, is_scalar_size,
    map_dest, map_operand,
};
use crate::pcode_passes::{
    InstLowerCtx, is_jit_noop_callother_for_mode, lower_one_op, redirect_dest,
};

/// Capability bit: `!priv_guard.enabled || priv_lvl >= 1`.
pub const CAP_PRIV_EL1_PLUS: u32 = 1 << 0;
/// Capability bit: `!priv_guard.enabled || priv_lvl >= 2`.
pub const CAP_PRIV_EL2_PLUS: u32 = 1 << 1;
/// Capability bit: `!priv_guard.enabled || priv_lvl >= 3`.
pub const CAP_PRIV_EL3_PLUS: u32 = 1 << 2;
/// Capability bit: `!priv_guard.enabled || priv_lvl >= 1 || priv_guard.allow_el0_cnt`.
pub const CAP_PRIV_ALLOW_CNT: u32 = 1 << 3;
/// Capability bit: `!priv_guard.enabled || priv_lvl != 1 || !priv_guard.trap_tvm`.
pub const CAP_PRIV_NO_TVM: u32 = 1 << 4;
/// Capability bit: `!priv_guard.enabled || priv_lvl != 1 || !priv_guard.trap_trvm`.
pub const CAP_PRIV_NO_TRVM: u32 = 1 << 5;
/// Capability bit: `!priv_guard.enabled || priv_lvl != 3`.
pub const CAP_PRIV_NO_UNDEF_EL3: u32 = 1 << 6;
/// Capability bit: `!priv_guard.enabled` (required for ops unconditionally denied when guard is ON).
pub const CAP_PRIV_DISABLED: u32 = 1 << 7;
/// Capability bit: AArch64 `irq_unmask_trap == false` (no masked pending IRQ awaiting `MSR DAIF*`).
pub const CAP_A64_NO_IRQ_TRAP: u32 = 1 << 8;

/// Capability bit: RISC-V `rdtime` (`0xc01`) fast slot read.
pub const CAP_RV_TIME: u32 = 1 << 18;
/// Capability bit: RISC-V `sscratch` / `mscratch` / `stvec` inline slot fast path.
pub const CAP_RV_CSR_FAST: u32 = 1 << 19;
/// Capability bit: RISC-V `sepc` (`0x141`) inline slot fast path (non-`sret` reads/writes).
pub const CAP_RV_SEPC: u32 = 1 << 20;
/// Capability bit: `x86_64` `rdtsc` / `rdtscp` live counter fast path.
pub const CAP_X86_TSC: u32 = 1 << 21;
/// Capability bit: `x86_64` `rdfsbase` / `rdgsbase` / `wrfsbase` / `wrgsbase` slot fast path.
pub const CAP_X86_SEGBASE: u32 = 1 << 22;
/// Capability bit: ARM32/Thumb CP15 `TPIDR*` / `MPIDR` / `CNTFRQ` fast path.
pub const CAP_ARM_TPIDR: u32 = 1 << 23;
/// Capability bit: ARM32 active privilege level `>= 1` (enforced even when `PrivGuard` is off).
pub const CAP_ARM_PL1: u32 = 1 << 24;

/// Slot assignments inside [`crate::abi::FastSysregState::regs`].
pub mod fast_sysreg_slot {
    /// `x86_64` `FS_BASE` / ARM32 `TPIDRURW` / RISC-V `sscratch`.
    pub const SLOT_0: u8 = 0;
    /// `x86_64` `GS_BASE` / ARM32 `TPIDRURO` / RISC-V `mscratch`.
    pub const SLOT_1: u8 = 1;
    /// ARM32 `TPIDRPRW` (RO in JIT) / RISC-V `stvec`.
    pub const SLOT_2: u8 = 2;
    /// ARM32 `MPIDR` (RO constant) / RISC-V `sepc`.
    pub const SLOT_3: u8 = 3;
    /// RISC-V `time` (`0xc01`, RO snapshot).
    pub const SLOT_4: u8 = 4;
}

const A64_PRIV_META_TVM_BIT: u64 = 1 << 16;
const A64_PRIV_META_TRVM_BIT: u64 = 1 << 17;
const A64_PRIV_META_UNDEF_EL3_BIT: u64 = 1 << 18;

const GEN_PRIV_META_TVM_BIT: u64 = 1 << 8;
const GEN_PRIV_META_TRVM_BIT: u64 = 1 << 9;

const ARM_CR_NAMES: [&str; 16] = [
    "cr0", "cr1", "cr2", "cr3", "cr4", "cr5", "cr6", "cr7", "cr8", "cr9", "cr10", "cr11", "cr12",
    "cr13", "cr14", "cr15",
];

/// Map packed `__gndli_a64_priv_check(meta)` metadata into an exact `FastSysregState::enable_mask`
/// capability requirement, or `None` if the mask cannot be represented directly.
#[inline]
#[must_use]
pub(crate) const fn a64_priv_meta_to_cap(meta: u64) -> Option<u32> {
    let min_no_cnt = (meta & 0xff) as u8;
    let min_with_cnt = ((meta >> 8) & 0xff) as u8;
    let mut cap = match (min_no_cnt, min_with_cnt) {
        (0, 0) => 0u32,
        (1, 0) => CAP_PRIV_ALLOW_CNT,
        (1, 1) => CAP_PRIV_EL1_PLUS,
        (2, 2) => CAP_PRIV_EL2_PLUS,
        (3, 3) => CAP_PRIV_EL3_PLUS,
        (4, 4) => CAP_PRIV_DISABLED,
        _ => return None,
    };
    if (meta & A64_PRIV_META_TVM_BIT) != 0 {
        cap |= CAP_PRIV_NO_TVM;
    }
    if (meta & A64_PRIV_META_TRVM_BIT) != 0 {
        cap |= CAP_PRIV_NO_TRVM;
    }
    if (meta & A64_PRIV_META_UNDEF_EL3_BIT) != 0 {
        cap |= CAP_PRIV_NO_UNDEF_EL3;
    }
    Some(cap)
}

/// Map packed `__gndli_priv_check(meta)` metadata into an exact `FastSysregState::enable_mask`
/// capability requirement, or `None` if the deny pattern is irregular.
#[inline]
#[must_use]
pub(crate) const fn gen_priv_meta_to_cap(meta: u64) -> Option<u32> {
    let deny_no_cnt = (meta & 0x0f) as u8;
    let deny_with_cnt = ((meta >> 4) & 0x0f) as u8;
    let mut cap = match (deny_no_cnt, deny_with_cnt) {
        (0b0000, 0b0000) => 0u32,
        (0b0001, 0b0000) => CAP_PRIV_ALLOW_CNT,
        (0b0001, 0b0001) => CAP_PRIV_EL1_PLUS,
        (0b0011, 0b0011) => CAP_PRIV_EL2_PLUS,
        (0b0111, 0b0111) => CAP_PRIV_EL3_PLUS,
        (0b1111, 0b1111) => CAP_PRIV_DISABLED,
        _ => return None,
    };
    if (meta & GEN_PRIV_META_TVM_BIT) != 0 {
        cap |= CAP_PRIV_NO_TVM;
    }
    if (meta & GEN_PRIV_META_TRVM_BIT) != 0 {
        cap |= CAP_PRIV_NO_TRVM;
    }
    Some(cap)
}

/// Map a 64-bit RISC-V `csreg` byte offset to a direct `(FastSysregKind, cap_mask)` pair when
/// eligible for inline fast-sysreg lowering.
#[inline]
#[must_use]
pub(crate) const fn rv64_fast_csr(
    byte_off: u32,
    size: u8,
    is_write: bool,
) -> Option<(FastSysregKind, u32)> {
    if size != 8 || (byte_off & 7) != 0 {
        return None;
    }
    let csr = byte_off >> 3;
    match (csr, is_write) {
        (0xc01, false) => Some((
            FastSysregKind::ReadSlot {
                slot: fast_sysreg_slot::SLOT_4,
            },
            CAP_RV_TIME,
        )),
        (0x140, false) => Some((
            FastSysregKind::ReadSlot {
                slot: fast_sysreg_slot::SLOT_0,
            },
            CAP_RV_CSR_FAST,
        )),
        (0x140, true) => Some((
            FastSysregKind::WriteSlot {
                slot: fast_sysreg_slot::SLOT_0,
            },
            CAP_RV_CSR_FAST,
        )),
        (0x340, false) => Some((
            FastSysregKind::ReadSlot {
                slot: fast_sysreg_slot::SLOT_1,
            },
            CAP_RV_CSR_FAST,
        )),
        (0x340, true) => Some((
            FastSysregKind::WriteSlot {
                slot: fast_sysreg_slot::SLOT_1,
            },
            CAP_RV_CSR_FAST,
        )),
        (0x105, false) => Some((
            FastSysregKind::ReadSlot {
                slot: fast_sysreg_slot::SLOT_2,
            },
            CAP_RV_CSR_FAST,
        )),
        (0x105, true) => Some((
            FastSysregKind::WriteSlot {
                slot: fast_sysreg_slot::SLOT_2,
            },
            CAP_RV_CSR_FAST,
        )),
        (0x141, false) => Some((
            FastSysregKind::ReadSlot {
                slot: fast_sysreg_slot::SLOT_3,
            },
            CAP_RV_SEPC,
        )),
        (0x141, true) => Some((
            FastSysregKind::WriteSlot {
                slot: fast_sysreg_slot::SLOT_3,
            },
            CAP_RV_SEPC,
        )),
        _ => None,
    }
}

/// Extract an optional leading `__gndli_priv_check(meta)` from a RISC-V `csreg` instruction,
/// returning `(required_cap_mask, remaining_ops)`.
#[must_use]
pub(crate) fn strip_leading_priv_check<'a>(
    raw_ops: &'a [PcodeInst],
    isa: &IsaInfo,
) -> Option<(u32, &'a [PcodeInst])> {
    let first = raw_ops.first()?;
    if first.op != PcodeOp::CallOther || first.output.is_some() {
        return None;
    }
    let name = callother_name(first, isa)?;
    let cap = match name {
        "__gndli_priv_check" => {
            let meta = first.inputs.get(1).filter(|v| v.space == isa.const_space)?;
            gen_priv_meta_to_cap(meta.offset)?
        }
        "__gndli_a64_priv_check" => {
            let meta = first.inputs.get(1).filter(|v| v.space == isa.const_space)?;
            a64_priv_meta_to_cap(meta.offset)?
        }
        _ => return None,
    };
    Some((cap, &raw_ops[1..]))
}

#[inline]
fn callother_name<'a>(pinst: &PcodeInst, isa: &'a IsaInfo) -> Option<&'a str> {
    let uid = pinst
        .user_op
        .or_else(|| pinst.inputs.first().map(|v| UserOpId(v.offset as u32)))?;
    isa.user_op_name(uid)
}

#[inline]
fn const_u32(vn: Option<&Varnode>, isa: &IsaInfo) -> Option<u32> {
    let v = vn?;
    (v.space == isa.const_space).then_some(v.offset as u32)
}

fn resolve_arm_cr_vn(vn: Option<&Varnode>, isa: &IsaInfo) -> Option<u32> {
    let v = vn?;
    if v.space == isa.const_space {
        return Some(v.offset as u32);
    }
    if v.space == isa.register_space {
        for (idx, name) in ARM_CR_NAMES.iter().enumerate() {
            if isa.registers.varnode_by_name(name) == Some(*v) {
                return Some(idx as u32);
            }
        }
    }
    None
}

enum FastCallOtherMatch {
    CheckCap(u32),
    Noop,
    DcZva(Varnode),
    FastRead {
        kind: FastSysregKind,
        cap_mask: u32,
        out: Varnode,
    },
    FastWrite {
        kind: FastSysregKind,
        cap_mask: u32,
        val: Varnode,
    },
}

fn classify_callother(
    pinst: &PcodeInst,
    isa: &IsaInfo,
    policy: LowerPolicy,
    addr_mask: u64,
) -> Option<FastCallOtherMatch> {
    let name = callother_name(pinst, isa)?;
    match name {
        "__gndli_a64_priv_check" if pinst.output.is_none() => {
            let meta = pinst.inputs.get(1).filter(|v| v.space == isa.const_space)?;
            Some(FastCallOtherMatch::CheckCap(a64_priv_meta_to_cap(
                meta.offset,
            )?))
        }
        "__gndli_priv_check" if pinst.output.is_none() => {
            let meta = pinst.inputs.get(1).filter(|v| v.space == isa.const_space)?;
            Some(FastCallOtherMatch::CheckCap(gen_priv_meta_to_cap(
                meta.offset,
            )?))
        }
        "__gndli_a64_daif_wr" if isa.arch == ArchId::Aarch64 && pinst.output.is_none() => {
            Some(FastCallOtherMatch::CheckCap(CAP_A64_NO_IRQ_TRAP))
        }
        "DC_ZVA"
            if isa.arch == ArchId::Aarch64
                && policy.allow_wide_store
                && addr_mask == u64::MAX
                && pinst.output.is_none()
                && pinst.inputs.len() == 2
                && pinst.inputs[1].size == 8 =>
        {
            Some(FastCallOtherMatch::DcZva(pinst.inputs[1]))
        }
        "rdtsc" | "rdtscp" if matches!(isa.arch, ArchId::X86 | ArchId::X86_64) => {
            let out = pinst.output?;
            Some(FastCallOtherMatch::FastRead {
                kind: FastSysregKind::ReadCounter { sub_cntvoff: false },
                cap_mask: CAP_X86_TSC,
                out,
            })
        }
        "rdfsbase" | "readfsbase" if isa.arch == ArchId::X86_64 => {
            let out = pinst.output?;
            Some(FastCallOtherMatch::FastRead {
                kind: FastSysregKind::ReadSlot {
                    slot: fast_sysreg_slot::SLOT_0,
                },
                cap_mask: CAP_X86_SEGBASE,
                out,
            })
        }
        "rdgsbase" | "readgsbase" if isa.arch == ArchId::X86_64 => {
            let out = pinst.output?;
            Some(FastCallOtherMatch::FastRead {
                kind: FastSysregKind::ReadSlot {
                    slot: fast_sysreg_slot::SLOT_1,
                },
                cap_mask: CAP_X86_SEGBASE,
                out,
            })
        }
        "wrfsbase" | "writefsbase"
            if isa.arch == ArchId::X86_64 && pinst.output.is_none() && pinst.inputs.len() >= 2 =>
        {
            Some(FastCallOtherMatch::FastWrite {
                kind: FastSysregKind::WriteSlot {
                    slot: fast_sysreg_slot::SLOT_0,
                },
                cap_mask: CAP_X86_SEGBASE,
                val: pinst.inputs[1],
            })
        }
        "wrgsbase" | "writegsbase"
            if isa.arch == ArchId::X86_64 && pinst.output.is_none() && pinst.inputs.len() >= 2 =>
        {
            Some(FastCallOtherMatch::FastWrite {
                kind: FastSysregKind::WriteSlot {
                    slot: fast_sysreg_slot::SLOT_1,
                },
                cap_mask: CAP_X86_SEGBASE,
                val: pinst.inputs[1],
            })
        }
        "coproc_movefrom_User_RW_Thread_and_Process_ID"
            if matches!(isa.arch, ArchId::Arm | ArchId::Thumb) =>
        {
            let out = pinst.output?;
            Some(FastCallOtherMatch::FastRead {
                kind: FastSysregKind::ReadSlot {
                    slot: fast_sysreg_slot::SLOT_0,
                },
                cap_mask: CAP_ARM_TPIDR,
                out,
            })
        }
        "coproc_movefrom_User_R_Thread_and_Process_ID"
            if matches!(isa.arch, ArchId::Arm | ArchId::Thumb) =>
        {
            let out = pinst.output?;
            Some(FastCallOtherMatch::FastRead {
                kind: FastSysregKind::ReadSlot {
                    slot: fast_sysreg_slot::SLOT_1,
                },
                cap_mask: CAP_ARM_TPIDR,
                out,
            })
        }
        "coproc_movefrom_Privileged_only_Thread_and_Process_ID"
            if matches!(isa.arch, ArchId::Arm | ArchId::Thumb) =>
        {
            let out = pinst.output?;
            Some(FastCallOtherMatch::FastRead {
                kind: FastSysregKind::ReadSlot {
                    slot: fast_sysreg_slot::SLOT_2,
                },
                cap_mask: CAP_ARM_TPIDR | CAP_ARM_PL1,
                out,
            })
        }
        "coproc_moveto_User_RW_Thread_and_Process_ID"
            if matches!(isa.arch, ArchId::Arm | ArchId::Thumb)
                && pinst.output.is_none()
                && pinst.inputs.len() >= 2 =>
        {
            Some(FastCallOtherMatch::FastWrite {
                kind: FastSysregKind::WriteSlot {
                    slot: fast_sysreg_slot::SLOT_0,
                },
                cap_mask: CAP_ARM_TPIDR,
                val: pinst.inputs[1],
            })
        }
        "coproc_moveto_User_R_Thread_and_Process_ID"
            if matches!(isa.arch, ArchId::Arm | ArchId::Thumb)
                && pinst.output.is_none()
                && pinst.inputs.len() >= 2 =>
        {
            Some(FastCallOtherMatch::FastWrite {
                kind: FastSysregKind::WriteSlot {
                    slot: fast_sysreg_slot::SLOT_1,
                },
                cap_mask: CAP_ARM_TPIDR | CAP_ARM_PL1,
                val: pinst.inputs[1],
            })
        }
        "coprocessor_movefromRt"
            if matches!(isa.arch, ArchId::Arm | ArchId::Thumb) && pinst.inputs.len() >= 6 =>
        {
            let out = pinst.output?;
            let cpn = const_u32(pinst.inputs.get(1), isa)?;
            let opc1 = const_u32(pinst.inputs.get(2), isa)?;
            let opc2 = const_u32(pinst.inputs.get(3), isa)?;
            let crn = resolve_arm_cr_vn(pinst.inputs.get(4), isa)?;
            let crm = resolve_arm_cr_vn(pinst.inputs.get(5), isa)?;
            let (kind, cap_mask) = match (cpn, opc1, crn, crm, opc2) {
                (15, 0, 13, 0, 2) => (
                    FastSysregKind::ReadSlot {
                        slot: fast_sysreg_slot::SLOT_0,
                    },
                    CAP_ARM_TPIDR,
                ),
                (15, 0, 13, 0, 3) => (
                    FastSysregKind::ReadSlot {
                        slot: fast_sysreg_slot::SLOT_1,
                    },
                    CAP_ARM_TPIDR,
                ),
                (15, 0, 13, 0, 4) => (
                    FastSysregKind::ReadSlot {
                        slot: fast_sysreg_slot::SLOT_2,
                    },
                    CAP_ARM_TPIDR | CAP_ARM_PL1,
                ),
                (15, 0, 0, 0, 5) => (
                    FastSysregKind::ReadSlot {
                        slot: fast_sysreg_slot::SLOT_3,
                    },
                    CAP_ARM_TPIDR | CAP_ARM_PL1,
                ),
                (15, 0, 14, 0, 0) => (FastSysregKind::ReadCntfrq, CAP_ARM_TPIDR),
                _ => return None,
            };
            Some(FastCallOtherMatch::FastRead {
                kind,
                cap_mask,
                out,
            })
        }
        "coprocessor_movetoRt"
            if matches!(isa.arch, ArchId::Arm | ArchId::Thumb)
                && pinst.output.is_none()
                && pinst.inputs.len() >= 7 =>
        {
            let cpn = const_u32(pinst.inputs.get(1), isa)?;
            let opc1 = const_u32(pinst.inputs.get(2), isa)?;
            let opc2 = const_u32(pinst.inputs.get(3), isa)?;
            let val = pinst.inputs[4];
            let crn = resolve_arm_cr_vn(pinst.inputs.get(5), isa)?;
            let crm = resolve_arm_cr_vn(pinst.inputs.get(6), isa)?;
            let (kind, cap_mask) = match (cpn, opc1, crn, crm, opc2) {
                (15, 0, 13, 0, 2) => (
                    FastSysregKind::WriteSlot {
                        slot: fast_sysreg_slot::SLOT_0,
                    },
                    CAP_ARM_TPIDR,
                ),
                (15, 0, 13, 0, 3) => (
                    FastSysregKind::WriteSlot {
                        slot: fast_sysreg_slot::SLOT_1,
                    },
                    CAP_ARM_TPIDR | CAP_ARM_PL1,
                ),
                _ => return None,
            };
            Some(FastCallOtherMatch::FastWrite {
                kind,
                cap_mask,
                val,
            })
        }
        n if pinst.output.is_none() && is_jit_noop_callother_for_mode(n, policy.single_vcpu) => {
            Some(FastCallOtherMatch::Noop)
        }
        _ => None,
    }
}

fn alloc_discard(uniq_end: &mut usize, cache: &mut Option<u32>) -> Result<u32, &'static str> {
    if let Some(off) = *cache {
        return Ok(off);
    }
    let aligned = uniq_end.saturating_add(7) & !7;
    let off = u32::try_from(aligned).map_err(|_| "fast sysreg discard overflow")?;
    if off > (i32::MAX as u32) - 8 {
        return Err("fast sysreg discard overflow");
    }
    *uniq_end = aligned.saturating_add(8);
    *cache = Some(off);
    Ok(off)
}

/// Attempts to lower a straight-line instruction containing fast system-register ops,
/// deterministic timer reads, or synthetic privilege/DAIF capability guards into native
/// [`OptOp::FastSysreg`] + scalar ops.
///
/// Returns `None` immediately for ordinary instructions (zero compile overhead on ALU/mem ops) or
/// when any op cannot be lowered cleanly (allowing normal `pcode_opt` / `CallOtherInline`
/// handling to run).
pub(crate) fn try_lower_fast_sysreg_inst(
    raw_ops: &[PcodeInst],
    isa: &IsaInfo,
    comps: &[UniqueComponent],
    addr_mask: u64,
    policy: LowerPolicy,
    zero_regs: &[Varnode],
    bounds: (&mut usize, &mut usize),
) -> Option<Vec<OptOp>> {
    if !policy.inline_safe_callothers || isa.endian != Endianness::Little || raw_ops.is_empty() {
        return None;
    }

    // Fast reject: check if any op is a fast-sysreg candidate and verify straight-line purity.
    let mut has_candidate = false;
    let mut entry_cap_mask = 0u32;
    let mut has_check_cap = false;

    for pinst in raw_ops {
        match pinst.op {
            PcodeOp::Branch
            | PcodeOp::CBranch
            | PcodeOp::BranchInd
            | PcodeOp::Call
            | PcodeOp::CallInd
            | PcodeOp::Return
            | PcodeOp::Load
            | PcodeOp::Store => return None,
            PcodeOp::CallOther => match classify_callother(pinst, isa, policy, addr_mask)? {
                FastCallOtherMatch::CheckCap(mask) => {
                    entry_cap_mask |= mask;
                    has_check_cap = true;
                    has_candidate = true;
                }
                FastCallOtherMatch::FastRead { .. } | FastCallOtherMatch::FastWrite { .. } => {
                    has_candidate = true;
                }
                FastCallOtherMatch::DcZva(_) | FastCallOtherMatch::Noop => {}
            },
            _ => {}
        }
    }
    if !has_candidate {
        return None;
    }

    // Commit lowering into temporary bounds so a partial failure never leaks `min_regs`/`uniq_end`.
    let (min_regs_out, uniq_end_out) = bounds;
    let mut min_regs = *min_regs_out;
    let mut uniq_end = *uniq_end_out;
    let mut discard_off: Option<u32> = None;

    let mut out = Vec::with_capacity(raw_ops.len() + 1);
    if has_check_cap {
        // Hoist all privilege & DAIF IRQ-unmask checks before any register mutation so bailout is
        // atomic with zero undo slots.
        out.push(OptOp::FastSysreg {
            kind: FastSysregKind::CheckCap,
            cap_mask: entry_cap_mask,
            dst: None,
            val: None,
        });
    }

    let lctx = InstLowerCtx {
        op_count: raw_ops.len(),
        inst_pc: 0,
        inst_next: 0,
        code_space: isa.default_space,
        isa,
        comps,
        addr_mask,
        is_last: false,
        is_arm: matches!(isa.arch, ArchId::Arm | ArchId::Thumb),
        allow_div_rem: false,
    };

    for (idx, pinst) in raw_ops.iter().enumerate() {
        if pinst.op == PcodeOp::CallOther {
            match classify_callother(pinst, isa, policy, addr_mask)? {
                FastCallOtherMatch::CheckCap(_) | FastCallOtherMatch::Noop => continue,
                FastCallOtherMatch::DcZva(addr_vn) => {
                    let addr = map_operand(addr_vn, isa, comps, &mut min_regs).ok()?; // HYGIENE: unsupported operand falls back to generic lowering
                    if addr.size() != 8 {
                        return None;
                    }
                    out.push(OptOp::ZeroCacheLine { addr });
                    continue;
                }
                FastCallOtherMatch::FastRead {
                    kind,
                    cap_mask,
                    out: out_vn,
                } => {
                    if !is_scalar_size(out_vn.size) {
                        return None;
                    }
                    let dst = if crate::direct_ram::wide16::overlaps_any(out_vn, zero_regs) {
                        let off = alloc_discard(&mut uniq_end, &mut discard_off).ok()?; // HYGIENE: unsupported operand falls back to generic lowering
                        OptDest::Unique {
                            offset: off,
                            size: out_vn.size as u8,
                        }
                    } else {
                        map_dest(out_vn, isa, comps, &mut min_regs).ok()? // HYGIENE: unsupported operand falls back to generic lowering
                    };
                    out.push(OptOp::FastSysreg {
                        kind,
                        cap_mask,
                        dst: Some(dst),
                        val: None,
                    });
                    continue;
                }
                FastCallOtherMatch::FastWrite {
                    kind,
                    cap_mask,
                    val: val_vn,
                } => {
                    if !is_scalar_size(val_vn.size) {
                        return None;
                    }
                    let val = map_operand(val_vn, isa, comps, &mut min_regs).ok()?; // HYGIENE: unsupported operand falls back to generic lowering
                    out.push(OptOp::FastSysreg {
                        kind,
                        cap_mask,
                        dst: None,
                        val: Some(val),
                    });
                    continue;
                }
            }
        }
        if let Some(out_vn) = pinst.output
            && crate::direct_ram::wide16::overlaps_any(out_vn, zero_regs)
        {
            continue;
        }
        let lowered = lower_one_op(&lctx, idx, pinst, &mut min_regs).ok()?; // HYGIENE: unsupported operand falls back to generic lowering
        out.push(lowered);
    }

    *min_regs_out = min_regs;
    *uniq_end_out = uniq_end;
    Some(out)
}

/// Returns `true` when `space` is a dedicated little-endian CSR address space (`csreg` / `csr`).
#[inline]
#[must_use]
pub(crate) fn is_csreg_space(isa: &IsaInfo, space: AddressSpaceId) -> bool {
    space != isa.default_space
        && isa.endian == Endianness::Little
        && isa.space(space).is_some_and(|sp| {
            sp.name.eq_ignore_ascii_case("csreg") || sp.name.eq_ignore_ascii_case("csr")
        })
}

/// Lowers a straight-line instruction referencing direct `csreg` varnodes (e.g. RISC-V `csrr`,
/// `csrw`, `csrs`, `csrc`, `csrrw`, `csrrs`, `csrrc`, `csrrwi`, `csrrsi`, `csrrci`) into scalar
/// ops plus [`OptOp::FastSysreg`] (for hot `sscratch`/`mscratch`/`stvec`/`sepc`/`cycle`/`time`/
/// `instret` when `use_fast_sysregs` is `true`) or [`OptOp::CsrAccess`], handling an optional
/// leading `__gndli_priv_check` guard inline.
// HYGIENE: internal lowering helper carries borrowed ISA/scratch context without boxing
#[expect(clippy::too_many_arguments)]
pub(crate) fn try_lower_csreg_inst(
    raw_ops: &[PcodeInst],
    isa: &IsaInfo,
    comps: &[UniqueComponent],
    addr_mask: u64,
    zero_regs: &[Varnode],
    use_fast_sysregs: bool,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Vec<OptOp>, &'static str>> {
    if isa.endian != Endianness::Little {
        return None;
    }
    let (priv_cap, body_ops) =
        if use_fast_sysregs && let Some((cap, rest)) = strip_leading_priv_check(raw_ops, isa) {
            (Some(cap), rest)
        } else {
            (None, raw_ops)
        };
    let has_csreg = body_ops.iter().any(|p| {
        p.output.is_some_and(|v| is_csreg_space(isa, v.space))
            || p.inputs.iter().any(|v| is_csreg_space(isa, v.space))
    });
    if !has_csreg {
        return None;
    }
    if body_ops.iter().any(|p| {
        matches!(
            p.op,
            PcodeOp::Branch
                | PcodeOp::CBranch
                | PcodeOp::BranchInd
                | PcodeOp::Call
                | PcodeOp::CallInd
                | PcodeOp::Return
                | PcodeOp::CallOther
                | PcodeOp::Load
                | PcodeOp::Store
        )
    }) {
        return None;
    }

    Some(lower_csreg_ops_inner(
        body_ops,
        isa,
        comps,
        addr_mask,
        zero_regs,
        priv_cap,
        use_fast_sysregs && isa.arch == ArchId::Riscv64,
        min_regs,
        uniq_end,
    ))
}

// HYGIENE: internal lowering helper carries borrowed ISA/scratch context without boxing
#[expect(clippy::too_many_arguments)]
fn lower_csreg_ops_inner(
    raw_ops: &[PcodeInst],
    isa: &IsaInfo,
    comps: &[UniqueComponent],
    addr_mask: u64,
    zero_regs: &[Varnode],
    priv_cap: Option<u32>,
    fast_rv64: bool,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Result<Vec<OptOp>, &'static str> {
    let mut out = Vec::with_capacity(raw_ops.len() + 3);
    if let Some(cap_mask) = priv_cap {
        out.push(OptOp::FastSysreg {
            kind: FastSysregKind::CheckCap,
            cap_mask,
            dst: None,
            val: None,
        });
    }
    let mut csr_writes = 0usize;
    let mut read_cache: Option<(AddressSpaceId, u32, u8, OptOperand)> = None;
    let mut discard_off: Option<u32> = None;

    let lctx = InstLowerCtx {
        op_count: raw_ops.len(),
        inst_pc: 0,
        inst_next: 0,
        code_space: isa.default_space,
        isa,
        comps,
        addr_mask,
        is_last: false,
        is_arm: false,
        allow_div_rem: false,
    };

    let emit_csr_read =
        |out: &mut Vec<OptOp>, space: AddressSpaceId, byte_off: u32, dst: OptDest, sz: u8| {
            if fast_rv64 && let Some((kind, cap_mask)) = rv64_fast_csr(byte_off, sz, false) {
                out.push(OptOp::FastSysreg {
                    kind,
                    cap_mask,
                    dst: Some(dst),
                    val: None,
                });
            } else {
                out.push(OptOp::CsrAccess {
                    space,
                    byte_offset: byte_off,
                    dst: Some(dst),
                    val: None,
                    size: sz,
                });
            }
        };
    let emit_csr_write =
        |out: &mut Vec<OptOp>, space: AddressSpaceId, byte_off: u32, val: OptOperand, sz: u8| {
            if fast_rv64 && let Some((kind, cap_mask)) = rv64_fast_csr(byte_off, sz, true) {
                out.push(OptOp::FastSysreg {
                    kind,
                    cap_mask,
                    dst: None,
                    val: Some(val),
                });
            } else {
                out.push(OptOp::CsrAccess {
                    space,
                    byte_offset: byte_off,
                    dst: None,
                    val: Some(val),
                    size: sz,
                });
            }
        };

    for (idx, pinst) in raw_ops.iter().enumerate() {
        if pinst.op == PcodeOp::Copy
            && pinst.inputs.len() == 1
            && let Some(out_vn) = pinst.output
        {
            let src_vn = pinst.inputs[0];
            if is_csreg_space(isa, src_vn.space) && !is_csreg_space(isa, out_vn.space) {
                if !is_scalar_size(src_vn.size) || src_vn.size != out_vn.size {
                    return Err("non-scalar csreg copy");
                }
                if csr_writes > 0 {
                    return Err("csreg read after write");
                }
                let byte_off = u32::try_from(src_vn.offset).map_err(|_| "csreg offset overflow")?;
                let sz = src_vn.size as u8;
                let dst = if crate::direct_ram::wide16::overlaps_any(out_vn, zero_regs) {
                    let off = alloc_discard(uniq_end, &mut discard_off)?;
                    OptDest::Unique {
                        offset: off,
                        size: sz,
                    }
                } else {
                    map_dest(out_vn, isa, comps, min_regs)?
                };
                if let Some((csp, coff, csz, cop)) = read_cache
                    && csp == src_vn.space
                    && coff == byte_off
                    && csz == sz
                {
                    out.push(OptOp::Alu {
                        op: PcodeOp::Copy,
                        dst,
                        lhs: cop,
                        rhs: None,
                    });
                } else {
                    emit_csr_read(&mut out, src_vn.space, byte_off, dst, sz);
                    if matches!(dst, OptDest::Unique { .. }) {
                        read_cache = Some((src_vn.space, byte_off, sz, dst.as_operand()));
                    }
                }
                continue;
            }
            if is_csreg_space(isa, out_vn.space) && !is_csreg_space(isa, src_vn.space) {
                if !is_scalar_size(out_vn.size) || src_vn.size != out_vn.size {
                    return Err("non-scalar csreg store");
                }
                let byte_off = u32::try_from(out_vn.offset).map_err(|_| "csreg offset overflow")?;
                let sz = out_vn.size as u8;
                let val = map_operand(src_vn, isa, comps, min_regs)?;
                csr_writes += 1;
                if csr_writes > 1 {
                    return Err("multiple csreg writes");
                }
                read_cache = None;
                emit_csr_write(&mut out, out_vn.space, byte_off, val, sz);
                continue;
            }
        }

        let mut mapped_inputs: Vec<OptOperand> = Vec::with_capacity(pinst.inputs.len());
        let mut has_csreg_in = false;
        for &inp in &pinst.inputs {
            if is_csreg_space(isa, inp.space) {
                has_csreg_in = true;
                if !is_scalar_size(inp.size) {
                    return Err("non-scalar csreg input");
                }
                if csr_writes > 0 {
                    return Err("csreg read after write");
                }
                let byte_off = u32::try_from(inp.offset).map_err(|_| "csreg offset overflow")?;
                let sz = inp.size as u8;
                if let Some((csp, coff, csz, cop)) = read_cache
                    && csp == inp.space
                    && coff == byte_off
                    && csz == sz
                {
                    mapped_inputs.push(cop);
                } else {
                    let tmp = crate::direct_ram::simd_callother::alloc_unique_slot(uniq_end, sz)?;
                    emit_csr_read(&mut out, inp.space, byte_off, tmp, sz);
                    read_cache = Some((inp.space, byte_off, sz, tmp.as_operand()));
                    mapped_inputs.push(tmp.as_operand());
                }
            } else {
                mapped_inputs.push(map_operand(inp, isa, comps, min_regs)?);
            }
        }

        let csreg_out = pinst.output.filter(|v| is_csreg_space(isa, v.space));
        if !has_csreg_in && csreg_out.is_none() {
            let mut lowered = lower_one_op(&lctx, idx, pinst, min_regs)?;
            if let Some(out_vn) = pinst.output
                && crate::direct_ram::wide16::overlaps_any(out_vn, zero_regs)
            {
                let off = alloc_discard(uniq_end, &mut discard_off)?;
                redirect_dest(&mut lowered, off);
            }
            out.push(lowered);
            continue;
        }

        let dst_vn = pinst.output.ok_or("csreg op missing output")?;
        if !is_scalar_size(dst_vn.size) {
            return Err("non-scalar csreg output");
        }
        let dst_sz = dst_vn.size as u8;
        let alu_dst = if csreg_out.is_some() {
            crate::direct_ram::simd_callother::alloc_unique_slot(uniq_end, dst_sz)?
        } else if crate::direct_ram::wide16::overlaps_any(dst_vn, zero_regs) {
            let off = alloc_discard(uniq_end, &mut discard_off)?;
            OptDest::Unique {
                offset: off,
                size: dst_sz,
            }
        } else {
            map_dest(dst_vn, isa, comps, min_regs)?
        };
        let alu = match (pinst.op, mapped_inputs.as_slice()) {
            (
                PcodeOp::Copy
                | PcodeOp::Int2Comp
                | PcodeOp::IntNegate
                | PcodeOp::IntZExt
                | PcodeOp::IntSExt
                | PcodeOp::BoolNegate
                | PcodeOp::PopCount
                | PcodeOp::LzCount,
                &[lhs],
            ) => OptOp::Alu {
                op: pinst.op,
                dst: alu_dst,
                lhs,
                rhs: None,
            },
            (
                PcodeOp::IntAdd
                | PcodeOp::IntSub
                | PcodeOp::IntAnd
                | PcodeOp::IntOr
                | PcodeOp::IntXor
                | PcodeOp::IntEqual
                | PcodeOp::IntNotEqual
                | PcodeOp::IntLess
                | PcodeOp::IntLessEqual
                | PcodeOp::IntSLess
                | PcodeOp::IntSLessEqual
                | PcodeOp::IntCarry
                | PcodeOp::IntSCarry
                | PcodeOp::IntSBorrow
                | PcodeOp::IntLeft
                | PcodeOp::IntRight
                | PcodeOp::IntSRight
                | PcodeOp::IntMult
                | PcodeOp::BoolXor
                | PcodeOp::BoolAnd
                | PcodeOp::BoolOr
                | PcodeOp::Piece,
                &[lhs, rhs],
            ) => OptOp::Alu {
                op: pinst.op,
                dst: alu_dst,
                lhs,
                rhs: Some(rhs),
            },
            _ => return Err("unsupported op with csreg operand"),
        };
        out.push(alu);
        if let Some(c_out) = csreg_out {
            let byte_off = u32::try_from(c_out.offset).map_err(|_| "csreg offset overflow")?;
            csr_writes += 1;
            if csr_writes > 1 {
                return Err("multiple csreg writes");
            }
            read_cache = None;
            emit_csr_write(
                &mut out,
                c_out.space,
                byte_off,
                alu_dst.as_operand(),
                dst_sz,
            );
        }
    }
    Ok(out)
}

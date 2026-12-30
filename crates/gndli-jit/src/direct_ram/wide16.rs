// SPDX-License-Identifier: MIT OR Apache-2.0
//! Little-endian 16-byte (`u128` / `XMM` / `Q`) P-Code scalarization, `BSF`/`BSR` bit-scan loop
//! recognition, and shared architecture metadata helpers split from `pcode_opt.rs` to keep every
//! module strictly under `1,200` LOC.
//!
//! Purely operates on [`PcodeInst`] and [`OptOp`] with zero `unsafe` code; compiles identically on
//! native and `wasm32`.

use gndli_core::{ArchId, Endianness, FastSet, Varnode, new_fast_set};
use gndli_sleigh::{IsaInfo, PcodeInst, PcodeOp};

use crate::pcode_opt::{
    LowerPolicy, OptDest, OptOp, OptOperand, UniqueComponent, is_scalar_size, map_dest, map_operand,
};

use super::{alloc_temp, is_const_space, resolve_rel_target, varnodes_overlap};

/// Returns `true` for side-effect-free barrier/hint `CALLOTHER` userops whose
/// `DefaultUserOpHandler` and `SysUserOpHandler` semantics are strictly `Continue(None)` with
/// no architectural register/memory writes and no privilege trap, gating `LOCK`/`UNLOCK`,
/// memory/cache barriers, and exclusive-monitor clears on `single_vcpu` so multi-vCPU
/// (`ParallelMttcg`) execution never elides synchronization instructions.
pub(crate) fn is_jit_noop_callother_for_mode(name: &str, single_vcpu: bool) -> bool {
    if matches!(
        name,
        "pause"
            | "Hint_Prefetch"
            | "PrefetchMemory"
            | "HintPreloadData"
            | "HintPreloadDataForWrite"
            | "HintPreloadInstruction"
            | "HintYield"
            | "HintDebug"
            | "Yield"
            | "ClearBranchHistory"
            | "SystemHintOp_BTI"
            | "SystemHintOp_DGH"
            | "SystemHintOp_NOP"
            | "SystemHintOp_YIELD"
            | "prefetchnta"
            | "prefetcht0"
            | "prefetcht1"
            | "prefetcht2"
            | "prefetchw"
    ) {
        return true;
    }
    single_vcpu
        && matches!(
            name,
            "LOCK"
                | "UNLOCK"
                | "DataMemoryBarrier"
                | "DataSynchronizationBarrier"
                | "LOAcquire"
                | "LORelease"
                | "SpeculationBarrier"
                | "ErrorSynchronizationBarrier"
                | "ProfilingSynchronizationBarrier"
                | "TraceSynchronizationBarrier"
                | "ConsumptionOfSpeculativeDataBarrier"
                | "PhysicalSpeculativeStoreBypassBarrier"
                | "SpeculativeStoreBypassBarrier"
                | "ClearExclusiveLocal"
                | "fence"
                | "mfence"
                | "lfence"
                | "sfence"
                | "clflush"
                | "clflushopt"
                | "clwb"
                | "SendEvent"
                | "SendEventLocally"
                | "SystemHintOp_CSDB"
                | "SystemHintOp_ESB"
                | "SystemHintOp_PSB"
                | "SystemHintOp_SB"
                | "SystemHintOp_SEVL"
                | "SystemHintOp_SEV"
                | "SystemHintOp_TSB"
        )
}

/// Stack-allocated list of hardwired architectural zero registers (`zero`/`x0`/`xzr`/`wzr`).
pub(crate) struct ZeroRegs {
    regs: [Varnode; 4],
    len: usize,
}

impl ZeroRegs {
    #[inline]
    pub(crate) fn as_slice(&self) -> &[Varnode] {
        &self.regs[..self.len]
    }
}

/// Collects hardwired architectural zero registers into a stack buffer (zero heap alloc).
pub(crate) fn collect_zero_regs(isa: &IsaInfo) -> ZeroRegs {
    let names: &[&str] = match isa.arch {
        ArchId::Riscv32 | ArchId::Riscv64 => &["zero", "x0"],
        ArchId::Aarch64 => &["xzr", "wzr", "XZR", "WZR"],
        _ => &[],
    };
    let dummy = Varnode {
        space: isa.const_space,
        offset: 0,
        size: 0,
    };
    let mut regs = [dummy; 4];
    let mut len = 0usize;
    for name in names {
        if let Some(vn) = isa.registers.varnode_by_name(name)
            && !regs[..len].contains(&vn)
            && len < regs.len()
        {
            regs[len] = vn;
            len += 1;
        }
    }
    ZeroRegs { regs, len }
}

/// Returns `true` if `vn` overlaps any varnode in `list`.
pub(crate) fn overlaps_any(vn: Varnode, list: &[Varnode]) -> bool {
    let vn_end = vn.offset.saturating_add(u64::from(vn.size));
    list.iter().any(|z| {
        z.space == vn.space
            && vn.offset < z.offset.saturating_add(u64::from(z.size))
            && vn_end > z.offset
    })
}

/// Collects architectural scratch/pseudo-register byte offsets (such as SLEIGH `tmp*` or
/// `xmmTmp*` slots) that never survive across an instruction boundary.
pub(crate) fn collect_arch_scratch_bytes(isa: &IsaInfo) -> FastSet<u32> {
    let names: &[&str] = match isa.arch {
        ArchId::Arm | ArchId::Thumb => &[
            "tmpCY",
            "tmpOV",
            "tmpNG",
            "tmpZR",
            "shift_carry",
            "mult_addr",
            "mult_dat8",
            "mult_dat16",
        ],
        ArchId::Aarch64 => &[
            "tmpCY",
            "tmpOV",
            "tmpNG",
            "tmpZR",
            "shift_carry",
            "tmp_ldXn",
            "TMPS1",
            "TMPD1",
        ],
        ArchId::X86 | ArchId::X86_64 => &["xmmTmp1", "xmmTmp2"],
        _ => &[],
    };
    let mut set = new_fast_set();
    for name in names {
        if let Some(vn) = isa.registers.varnode_by_name(name)
            && let Ok(base) = u32::try_from(vn.offset)
        {
            for b in 0..vn.size {
                if let Some(off) = base.checked_add(b) {
                    set.insert(off);
                }
            }
        }
    }
    set
}

/// Returns `true` for load-exclusive mnemonics that must arm the exclusive monitor in Tier-0
/// unless paired with a matching store-exclusive in the same basic block.
pub(crate) fn is_exclusive_load_mnemonic(arch: ArchId, mnemonic: &str) -> bool {
    let lower = mnemonic.to_ascii_lowercase();
    match arch {
        ArchId::Aarch64 => matches!(
            lower.as_str(),
            "ldxr" | "ldxrb" | "ldxrh" | "ldaxr" | "ldaxrb" | "ldaxrh" | "ldxp" | "ldaxp"
        ),
        ArchId::Arm | ArchId::Thumb => lower.starts_with("ldrex") || lower.starts_with("ldaex"),
        ArchId::Riscv32 | ArchId::Riscv64 => lower.starts_with("lr.w") || lower.starts_with("lr.d"),
        _ => false,
    }
}

#[inline]
fn starts_with_ci(s: &str, prefix: &str) -> bool {
    s.len() >= prefix.len()
        && s.is_char_boundary(prefix.len())
        && s[..prefix.len()].eq_ignore_ascii_case(prefix)
}

/// Returns `true` for atomic/ordering memory mnemonics matching `gndli-emu`'s `is_atomic` flag.
pub(crate) fn is_atomic_insn_mnemonic(arch: ArchId, mnemonic: &str) -> bool {
    match arch {
        ArchId::X86 | ArchId::X86_64 => {
            starts_with_ci(mnemonic, "lock")
                || ["xchg", "cmpxchg", "cmpxchg8b", "cmpxchg16b", "xadd"]
                    .iter()
                    .any(|p| mnemonic.eq_ignore_ascii_case(p))
        }
        ArchId::Aarch64 => {
            [
                "stxr", "stlxr", "ldar", "stlr", "cas", "swp", "ldadd", "ldclr", "ldeor", "ldset",
                "ldsmax", "ldsmin", "ldumax", "ldumin", "stadd", "stclr", "steor", "stset",
            ]
            .iter()
            .any(|p| starts_with_ci(mnemonic, p))
                || mnemonic.eq_ignore_ascii_case("stxp")
                || mnemonic.eq_ignore_ascii_case("stlxp")
        }
        ArchId::Arm | ArchId::Thumb => ["strex", "stlex", "lda", "stl", "swp"]
            .iter()
            .any(|p| starts_with_ci(mnemonic, p)),
        ArchId::Riscv32 | ArchId::Riscv64 => {
            starts_with_ci(mnemonic, "sc.") || starts_with_ci(mnemonic, "amo")
        }
        ArchId::Mips32 | ArchId::Mips64 => ["ll", "lld", "sc", "scd"]
            .iter()
            .any(|p| mnemonic.eq_ignore_ascii_case(p)),
        ArchId::Custom(_) => false,
    }
}

fn const_vn(isa: &IsaInfo, value: u64, size: u32) -> Varnode {
    Varnode {
        space: isa.const_space,
        offset: value,
        size,
    }
}

fn mk_op(op: PcodeOp, output: Option<Varnode>, inputs: Vec<Varnode>) -> PcodeInst {
    PcodeInst {
        op,
        output,
        inputs,
        target_space: None,
        user_op: None,
    }
}

struct SplitVn {
    lo: Varnode,
    hi: Varnode,
}

fn split_vn16(vn: Varnode, isa: &IsaInfo) -> Option<SplitVn> {
    if vn.size != 16 {
        return None;
    }
    if is_const_space(isa, vn) {
        return Some(SplitVn {
            lo: const_vn(isa, vn.offset, 8),
            hi: const_vn(isa, 0, 8),
        });
    }
    if vn.space == isa.register_space || vn.space == isa.unique_space {
        let hi_off = vn.offset.checked_add(8)?;
        return Some(SplitVn {
            lo: Varnode {
                space: vn.space,
                offset: vn.offset,
                size: 8,
            },
            hi: Varnode {
                space: vn.space,
                offset: hi_off,
                size: 8,
            },
        });
    }
    None
}

fn max_unique_end(ops: &[PcodeInst], isa: &IsaInfo) -> u64 {
    let mut end = 0u64;
    let mut bump = |vn: Varnode| {
        if vn.space == isa.unique_space {
            end = end.max(vn.offset.saturating_add(u64::from(vn.size)));
        }
    };
    for inst in ops {
        if let Some(out) = inst.output {
            bump(out);
        }
        for &inp in &inst.inputs {
            bump(inp);
        }
    }
    end
}

fn is_rel_branch_op(op: PcodeOp) -> bool {
    matches!(op, PcodeOp::Branch | PcodeOp::CBranch)
}

fn signed_delta(target_vn: Varnode) -> i64 {
    let bits = target_vn.size.clamp(1, 8) * 8;
    if bits == 64 {
        target_vn.offset as i64
    } else {
        let shift = 64 - bits;
        ((target_vn.offset << shift) as i64) >> shift
    }
}

fn vn_used_outside(ops: &[PcodeInst], start: usize, end: usize, vn: Varnode) -> bool {
    for (idx, inst) in ops.iter().enumerate() {
        if idx >= start && idx < end {
            continue;
        }
        if inst.output.is_some_and(|o| varnodes_overlap(o, vn)) {
            return true;
        }
        if inst.inputs.iter().any(|&i| varnodes_overlap(i, vn)) {
            return true;
        }
    }
    false
}

/// Rewrites Ghidra SLEIGH's canonical 6-op `BSF` (count trailing zeros) or `BSR` (highest set
/// bit) bit-scan loop into branchless `LzCount` P-Code ops while preserving the surrounding
/// `src == 0` guard and `ZF` flag semantics verbatim.
fn try_rewrite_bitscan(ops: &[PcodeInst], isa: &IsaInfo) -> Option<Vec<PcodeInst>> {
    if !matches!(isa.arch, ArchId::X86 | ArchId::X86_64) || ops.len() < 10 {
        return None;
    }
    // Locate the first backward relative `Branch` of delta -5 (`i - 5` is loop head `h`).
    let back_idx = ops.iter().enumerate().position(|(i, inst)| {
        inst.op == PcodeOp::Branch
            && i >= 9
            && inst
                .inputs
                .first()
                .is_some_and(|&t| is_const_space(isa, t) && signed_delta(t) == -5)
    })?;
    let h = back_idx - 5;
    let init = &ops[h - 4];
    let zf_cmp = &ops[h - 3];
    let zf_eq = &ops[h - 2];
    let zf_br = &ops[h - 1];
    let shr = &ops[h];
    let and1 = &ops[h + 1];
    let ne0 = &ops[h + 2];
    let exit_br = &ops[h + 3];
    let step = &ops[h + 4];

    if init.op != PcodeOp::Copy
        || zf_cmp.op != PcodeOp::IntEqual
        || zf_eq.op != PcodeOp::IntEqual
        || zf_br.op != PcodeOp::CBranch
        || shr.op != PcodeOp::IntRight
        || and1.op != PcodeOp::IntAnd
        || ne0.op != PcodeOp::IntNotEqual
        || exit_br.op != PcodeOp::CBranch
        || !matches!(step.op, PcodeOp::IntAdd | PcodeOp::IntSub)
    {
        return None;
    }
    let cnt = init.output?;
    if cnt.space != isa.unique_space || !matches!(cnt.size, 2 | 4 | 8) {
        return None;
    }
    let bits = u64::from(cnt.size) * 8;
    let init_val = *init.inputs.first()?;
    if !is_const_space(isa, init_val) {
        return None;
    }
    let is_bsf = match (step.op, init_val.offset) {
        (PcodeOp::IntAdd, 0) => true,
        (PcodeOp::IntSub, v) if v == bits - 1 => false,
        _ => return None,
    };
    let zf_vn = zf_cmp.output?;
    let src = *zf_cmp.inputs.first()?;
    let zf_zero = *zf_cmp.inputs.get(1)?;
    if src.size != cnt.size
        || !is_const_space(isa, zf_zero)
        || zf_zero.offset != 0
        || varnodes_overlap(src, cnt)
        || varnodes_overlap(src, zf_vn)
    {
        return None;
    }
    if !(zf_eq.inputs.len() == 2
        && zf_eq.inputs[0] == zf_vn
        && is_const_space(isa, zf_eq.inputs[1])
        && zf_eq.inputs[1].offset == 1)
    {
        return None;
    }
    let Ok(zf_br_tgt) = resolve_rel_target(h - 1, ops.len(), *zf_br.inputs.first()?) else {
        return None;
    };
    if zf_br.inputs.get(1).copied() != zf_eq.output || zf_br_tgt != ops.len() {
        return None;
    }
    let t1 = shr.output?;
    let t2 = and1.output?;
    let t3 = ne0.output?;
    if shr.inputs.len() != 2 || shr.inputs[0] != src || shr.inputs[1] != cnt {
        return None;
    }
    if and1.inputs.len() != 2
        || and1.inputs[0] != t1
        || !is_const_space(isa, and1.inputs[1])
        || and1.inputs[1].offset != 1
    {
        return None;
    }
    if ne0.inputs.len() != 2
        || ne0.inputs[0] != t2
        || !is_const_space(isa, ne0.inputs[1])
        || ne0.inputs[1].offset != 0
    {
        return None;
    }
    if exit_br.inputs.len() < 2
        || !is_const_space(isa, exit_br.inputs[0])
        || signed_delta(exit_br.inputs[0]) != 3
        || exit_br.inputs[1] != t3
    {
        return None;
    }
    if step.output != Some(cnt)
        || step.inputs.len() != 2
        || step.inputs[0] != cnt
        || !is_const_space(isa, step.inputs[1])
        || step.inputs[1].offset != 1
    {
        return None;
    }
    for tmp in [t1, t2, t3] {
        if tmp.space != isa.unique_space || vn_used_outside(ops, h, h + 6, tmp) {
            return None;
        }
    }
    // Reject if any other op in the instruction is a relative branch (so only `zf_br` needs patch).
    for (idx, inst) in ops.iter().enumerate() {
        if idx != h - 1
            && idx != h + 3
            && idx != h + 5
            && is_rel_branch_op(inst.op)
            && inst.inputs.first().is_some_and(|&t| is_const_space(isa, t))
        {
            return None;
        }
    }

    let mut next_u = max_unique_end(ops, isa);
    let mut out = Vec::with_capacity(ops.len());
    out.extend_from_slice(&ops[..h]);
    let sz = cnt.size;
    let lz = match alloc_temp(isa, &mut next_u, sz) {
        Ok(v) => v,
        Err(_err) => return None,
    };
    if is_bsf {
        let neg = match alloc_temp(isa, &mut next_u, sz) {
            Ok(v) => v,
            Err(_err) => return None,
        };
        let lsb = match alloc_temp(isa, &mut next_u, sz) {
            Ok(v) => v,
            Err(_err) => return None,
        };
        out.push(mk_op(PcodeOp::Int2Comp, Some(neg), vec![src]));
        out.push(mk_op(PcodeOp::IntAnd, Some(lsb), vec![src, neg]));
        out.push(mk_op(PcodeOp::LzCount, Some(lz), vec![lsb]));
    } else {
        out.push(mk_op(PcodeOp::LzCount, Some(lz), vec![src]));
    }
    out.push(mk_op(
        PcodeOp::IntSub,
        Some(cnt),
        vec![const_vn(isa, bits - 1, sz), lz],
    ));
    out.extend_from_slice(&ops[h + 6..]);
    let new_delta = (out.len() - (h - 1)) as u64;
    out[h - 1].inputs[0].offset = new_delta;
    Some(out)
}

fn has_expandable_w16(inst: &PcodeInst) -> bool {
    let out16 = inst.output.is_some_and(|v| v.size == 16);
    let in16 = inst.inputs.iter().any(|v| v.size == 16);
    if !out16 && !in16 {
        return false;
    }
    matches!(
        inst.op,
        PcodeOp::Copy
            | PcodeOp::IntAnd
            | PcodeOp::IntOr
            | PcodeOp::IntXor
            | PcodeOp::IntNegate
            | PcodeOp::IntZExt
            | PcodeOp::IntSExt
            | PcodeOp::IntEqual
            | PcodeOp::IntNotEqual
            | PcodeOp::Piece
            | PcodeOp::IntRight
            | PcodeOp::IntLeft
            | PcodeOp::IntAdd
            | PcodeOp::IntSub
    )
}

/// Scalarizes supported 16-byte little-endian P-Code ops into pairs of 8-byte ops and rewrites
/// canonical `BSF`/`BSR` bit-scan loops into branchless `LzCount` sequences.
///
/// Returns `None` without allocating when `ops` contains neither pattern.
pub(crate) fn expand_wide16_and_bitscan(
    ops: &[PcodeInst],
    isa: &IsaInfo,
) -> Option<Vec<PcodeInst>> {
    if isa.endian != Endianness::Little {
        return None;
    }
    let has_bwd = ops.iter().any(|inst| {
        inst.op == PcodeOp::Branch
            && inst
                .inputs
                .first()
                .is_some_and(|&t| is_const_space(isa, t) && matches!(signed_delta(t), -6..=-4))
    });
    let bitscan_rewritten = if has_bwd {
        try_rewrite_bitscan(ops, isa)
            .or_else(|| super::simd_callother::try_rewrite_extra_bitscan(ops, isa))
    } else {
        None
    };
    let cur: &[PcodeInst] = bitscan_rewritten.as_deref().unwrap_or(ops);
    if !cur.iter().any(has_expandable_w16) {
        return bitscan_rewritten;
    }

    let mut next_u = max_unique_end(cur, isa);
    let mut const_u: gndli_core::FastMap<(u64, u32), u64> = gndli_core::new_fast_map();
    let mut out = Vec::with_capacity(cur.len() * 2);
    let mut orig_to_new = Vec::with_capacity(cur.len() + 1);
    let mut patches: Vec<(usize, usize)> = Vec::new();
    let mut changed = false;

    let eval_const = |vn: Varnode, map: &gndli_core::FastMap<(u64, u32), u64>| -> Option<u64> {
        if !is_scalar_size(vn.size) {
            return None;
        }
        let mask = if vn.size == 8 {
            u64::MAX
        } else {
            (1u64 << (vn.size * 8)) - 1
        };
        if is_const_space(isa, vn) {
            Some(vn.offset & mask)
        } else if vn.space == isa.unique_space {
            map.get(&(vn.offset, vn.size)).copied().map(|v| v & mask)
        } else {
            None
        }
    };

    for (orig_idx, inst) in cur.iter().enumerate() {
        orig_to_new.push(out.len());
        if patches.iter().any(|&(_, tgt)| tgt == orig_idx) {
            const_u.clear();
        }
        if is_rel_branch_op(inst.op)
            && let Some(&t) = inst.inputs.first()
            && is_const_space(isa, t)
        {
            const_u.clear();
            let Ok(target_idx) = resolve_rel_target(orig_idx, cur.len(), t) else {
                return bitscan_rewritten;
            };
            patches.push((out.len(), target_idx));
            out.push(inst.clone());
            continue;
        }
        if has_expandable_w16(inst) {
            let mut patched_inst;
            let inst_ref = if matches!(inst.op, PcodeOp::IntRight | PcodeOp::IntLeft)
                && inst.inputs.len() == 2
                && !is_const_space(isa, inst.inputs[1])
                && let Some(kv) = eval_const(inst.inputs[1], &const_u)
            {
                patched_inst = inst.clone();
                patched_inst.inputs[1] = const_vn(isa, kv, inst.inputs[1].size);
                &patched_inst
            } else {
                inst
            };
            if let Some(expanded) = expand_one_w16(inst_ref, isa, &mut next_u) {
                if let Some(o) = inst.output
                    && o.space == isa.unique_space
                {
                    let oe = o.offset.saturating_add(u64::from(o.size));
                    const_u.retain(|&(ko, ks), _| {
                        ko.saturating_add(u64::from(ks)) <= o.offset || ko >= oe
                    });
                }
                out.extend(expanded);
                changed = true;
                continue;
            }
        }
        if let Some(o) = inst.output
            && o.space == isa.unique_space
        {
            let cv = if is_scalar_size(o.size) {
                match inst.op {
                    PcodeOp::Copy if inst.inputs.len() == 1 => eval_const(inst.inputs[0], &const_u),
                    PcodeOp::IntMult if inst.inputs.len() == 2 => {
                        match (
                            eval_const(inst.inputs[0], &const_u),
                            eval_const(inst.inputs[1], &const_u),
                        ) {
                            (Some(a), Some(b)) => Some(a.wrapping_mul(b)),
                            _ => None,
                        }
                    }
                    _ => None,
                }
            } else {
                None
            };
            let oe = o.offset.saturating_add(u64::from(o.size));
            const_u.retain(|&(ko, ks), _| ko.saturating_add(u64::from(ks)) <= o.offset || ko >= oe);
            if let Some(v) = cv {
                let mask = if o.size == 8 {
                    u64::MAX
                } else {
                    (1u64 << (o.size * 8)) - 1
                };
                const_u.insert((o.offset, o.size), v & mask);
            }
        }
        out.push(inst.clone());
    }
    orig_to_new.push(out.len());
    if !changed {
        return bitscan_rewritten;
    }
    for (new_idx, orig_target) in patches {
        let new_target = orig_to_new[orig_target];
        let delta = (new_target as i64) - (new_idx as i64);
        let tbits = out[new_idx].inputs[0].size.clamp(1, 8) * 8;
        if tbits < 64 && delta > (1i64 << (tbits - 1)) - 1 {
            return bitscan_rewritten;
        }
        out[new_idx].inputs[0].offset = delta as u64;
    }
    Some(out)
}

fn alloc_opt(isa: &IsaInfo, nu: &mut u64, size: u32) -> Option<Varnode> {
    let res = alloc_temp(isa, nu, size);
    match res {
        Ok(v) => Some(v),
        Err(msg) => {
            debug_assert!(!msg.is_empty());
            None
        }
    }
}

fn expand_one_w16(inst: &PcodeInst, isa: &IsaInfo, next_u: &mut u64) -> Option<Vec<PcodeInst>> {
    let dst = inst.output?;
    let tmp8 = |nu: &mut u64| -> Option<Varnode> { alloc_opt(isa, nu, 8) };
    match inst.op {
        PcodeOp::Copy if dst.size == 16 && inst.inputs.len() == 1 => {
            let src = inst.inputs[0];
            if dst == src {
                return Some(Vec::new());
            }
            let SplitVn { lo: dl, hi: dh } = split_vn16(dst, isa)?;
            let SplitVn { lo: sl, hi: sh } = split_vn16(src, isa)?;
            if varnodes_overlap(dst, src) {
                let tl = tmp8(next_u)?;
                let th = tmp8(next_u)?;
                Some(vec![
                    mk_op(PcodeOp::Copy, Some(tl), vec![sl]),
                    mk_op(PcodeOp::Copy, Some(th), vec![sh]),
                    mk_op(PcodeOp::Copy, Some(dl), vec![tl]),
                    mk_op(PcodeOp::Copy, Some(dh), vec![th]),
                ])
            } else {
                Some(vec![
                    mk_op(PcodeOp::Copy, Some(dl), vec![sl]),
                    mk_op(PcodeOp::Copy, Some(dh), vec![sh]),
                ])
            }
        }
        PcodeOp::IntNegate if dst.size == 16 && inst.inputs.len() == 1 => {
            let src = inst.inputs[0];
            let SplitVn { lo: dl, hi: dh } = split_vn16(dst, isa)?;
            let SplitVn { lo: sl, hi: sh } = split_vn16(src, isa)?;
            let partial = varnodes_overlap(dst, src) && dst != src;
            if partial {
                let tl = tmp8(next_u)?;
                let th = tmp8(next_u)?;
                Some(vec![
                    mk_op(PcodeOp::IntNegate, Some(tl), vec![sl]),
                    mk_op(PcodeOp::IntNegate, Some(th), vec![sh]),
                    mk_op(PcodeOp::Copy, Some(dl), vec![tl]),
                    mk_op(PcodeOp::Copy, Some(dh), vec![th]),
                ])
            } else {
                Some(vec![
                    mk_op(PcodeOp::IntNegate, Some(dl), vec![sl]),
                    mk_op(PcodeOp::IntNegate, Some(dh), vec![sh]),
                ])
            }
        }
        PcodeOp::IntAnd | PcodeOp::IntOr | PcodeOp::IntXor
            if dst.size == 16 && inst.inputs.len() == 2 =>
        {
            let (a, b) = (inst.inputs[0], inst.inputs[1]);
            let SplitVn { lo: dl, hi: dh } = split_vn16(dst, isa)?;
            let SplitVn { lo: al, hi: ah } = split_vn16(a, isa)?;
            let SplitVn { lo: bl, hi: bh } = split_vn16(b, isa)?;
            let partial =
                (varnodes_overlap(dst, a) && dst != a) || (varnodes_overlap(dst, b) && dst != b);
            if partial {
                let tl = tmp8(next_u)?;
                let th = tmp8(next_u)?;
                Some(vec![
                    mk_op(inst.op, Some(tl), vec![al, bl]),
                    mk_op(inst.op, Some(th), vec![ah, bh]),
                    mk_op(PcodeOp::Copy, Some(dl), vec![tl]),
                    mk_op(PcodeOp::Copy, Some(dh), vec![th]),
                ])
            } else {
                Some(vec![
                    mk_op(inst.op, Some(dl), vec![al, bl]),
                    mk_op(inst.op, Some(dh), vec![ah, bh]),
                ])
            }
        }
        PcodeOp::IntZExt | PcodeOp::IntSExt
            if dst.size == 16 && inst.inputs.len() == 1 && is_scalar_size(inst.inputs[0].size) =>
        {
            let src = inst.inputs[0];
            let SplitVn { lo: dl, hi: dh } = split_vn16(dst, isa)?;
            let lo_op = if src.size == 8 {
                PcodeOp::Copy
            } else {
                inst.op
            };
            let target_lo = if varnodes_overlap(dst, src) {
                tmp8(next_u)?
            } else {
                dl
            };
            let mut v = vec![mk_op(lo_op, Some(target_lo), vec![src])];
            if inst.op == PcodeOp::IntZExt {
                v.push(mk_op(PcodeOp::Copy, Some(dh), vec![const_vn(isa, 0, 8)]));
            } else {
                v.push(mk_op(
                    PcodeOp::IntSRight,
                    Some(dh),
                    vec![target_lo, const_vn(isa, 63, 4)],
                ));
            }
            if target_lo != dl {
                v.push(mk_op(PcodeOp::Copy, Some(dl), vec![target_lo]));
            }
            Some(v)
        }
        PcodeOp::Piece
            if dst.size == 16
                && inst.inputs.len() == 2
                && inst.inputs[0].size == 8
                && inst.inputs[1].size == 8 =>
        {
            let (hi, lo) = (inst.inputs[0], inst.inputs[1]);
            let SplitVn { lo: dl, hi: dh } = split_vn16(dst, isa)?;
            if varnodes_overlap(dl, hi) || varnodes_overlap(dh, lo) {
                let tl = tmp8(next_u)?;
                let th = tmp8(next_u)?;
                Some(vec![
                    mk_op(PcodeOp::Copy, Some(tl), vec![lo]),
                    mk_op(PcodeOp::Copy, Some(th), vec![hi]),
                    mk_op(PcodeOp::Copy, Some(dl), vec![tl]),
                    mk_op(PcodeOp::Copy, Some(dh), vec![th]),
                ])
            } else {
                Some(vec![
                    mk_op(PcodeOp::Copy, Some(dl), vec![lo]),
                    mk_op(PcodeOp::Copy, Some(dh), vec![hi]),
                ])
            }
        }
        PcodeOp::IntEqual | PcodeOp::IntNotEqual if dst.size == 1 && inst.inputs.len() == 2 => {
            let SplitVn { lo: al, hi: ah } = split_vn16(inst.inputs[0], isa)?;
            let SplitVn { lo: bl, hi: bh } = split_vn16(inst.inputs[1], isa)?;
            let t0 = alloc_opt(isa, next_u, 1)?;
            let t1 = alloc_opt(isa, next_u, 1)?;
            let comb = if inst.op == PcodeOp::IntEqual {
                PcodeOp::BoolAnd
            } else {
                PcodeOp::BoolOr
            };
            Some(vec![
                mk_op(inst.op, Some(t0), vec![al, bl]),
                mk_op(inst.op, Some(t1), vec![ah, bh]),
                mk_op(comb, Some(dst), vec![t0, t1]),
            ])
        }
        PcodeOp::IntAdd | PcodeOp::IntSub if dst.size == 16 && inst.inputs.len() == 2 => {
            let SplitVn { lo: dl, hi: dh } = split_vn16(dst, isa)?;
            let SplitVn { lo: al, hi: ah } = split_vn16(inst.inputs[0], isa)?;
            let SplitVn { lo: bl, hi: bh } = split_vn16(inst.inputs[1], isa)?;
            let carry = alloc_opt(isa, next_u, 1)?;
            let cext = tmp8(next_u)?;
            let tlo = tmp8(next_u)?;
            let thi = tmp8(next_u)?;
            let c_op = if inst.op == PcodeOp::IntAdd {
                PcodeOp::IntCarry
            } else {
                PcodeOp::IntLess
            };
            Some(vec![
                mk_op(c_op, Some(carry), vec![al, bl]),
                mk_op(PcodeOp::IntZExt, Some(cext), vec![carry]),
                mk_op(inst.op, Some(tlo), vec![al, bl]),
                mk_op(inst.op, Some(thi), vec![ah, bh]),
                mk_op(PcodeOp::Copy, Some(dl), vec![tlo]),
                mk_op(inst.op, Some(dh), vec![thi, cext]),
            ])
        }
        PcodeOp::IntRight | PcodeOp::IntLeft if dst.size == 16 && inst.inputs.len() == 2 => {
            let amt_vn = inst.inputs[1];
            if !is_const_space(isa, amt_vn) || !is_scalar_size(amt_vn.size) {
                return None;
            }
            let mask = if amt_vn.size == 8 {
                u64::MAX
            } else {
                (1u64 << (amt_vn.size * 8)) - 1
            };
            let k = amt_vn.offset & mask;
            let SplitVn { lo: dl, hi: dh } = split_vn16(dst, isa)?;
            let SplitVn { lo: al, hi: ah } = split_vn16(inst.inputs[0], isa)?;
            let tl = tmp8(next_u)?;
            let th = tmp8(next_u)?;
            let mut v = Vec::with_capacity(7);
            if k == 0 {
                v.push(mk_op(PcodeOp::Copy, Some(tl), vec![al]));
                v.push(mk_op(PcodeOp::Copy, Some(th), vec![ah]));
            } else if k >= 128 {
                v.push(mk_op(PcodeOp::Copy, Some(tl), vec![const_vn(isa, 0, 8)]));
                v.push(mk_op(PcodeOp::Copy, Some(th), vec![const_vn(isa, 0, 8)]));
            } else if inst.op == PcodeOp::IntRight {
                if k == 64 {
                    v.push(mk_op(PcodeOp::Copy, Some(tl), vec![ah]));
                } else if k > 64 {
                    v.push(mk_op(
                        PcodeOp::IntRight,
                        Some(tl),
                        vec![ah, const_vn(isa, k - 64, 4)],
                    ));
                } else {
                    let p0 = tmp8(next_u)?;
                    let p1 = tmp8(next_u)?;
                    v.push(mk_op(
                        PcodeOp::IntRight,
                        Some(p0),
                        vec![al, const_vn(isa, k, 4)],
                    ));
                    v.push(mk_op(
                        PcodeOp::IntLeft,
                        Some(p1),
                        vec![ah, const_vn(isa, 64 - k, 4)],
                    ));
                    v.push(mk_op(PcodeOp::IntOr, Some(tl), vec![p0, p1]));
                }
                if k >= 64 {
                    v.push(mk_op(PcodeOp::Copy, Some(th), vec![const_vn(isa, 0, 8)]));
                } else {
                    v.push(mk_op(
                        PcodeOp::IntRight,
                        Some(th),
                        vec![ah, const_vn(isa, k, 4)],
                    ));
                }
            } else {
                if k >= 64 {
                    v.push(mk_op(PcodeOp::Copy, Some(tl), vec![const_vn(isa, 0, 8)]));
                } else {
                    v.push(mk_op(
                        PcodeOp::IntLeft,
                        Some(tl),
                        vec![al, const_vn(isa, k, 4)],
                    ));
                }
                if k == 64 {
                    v.push(mk_op(PcodeOp::Copy, Some(th), vec![al]));
                } else if k > 64 {
                    v.push(mk_op(
                        PcodeOp::IntLeft,
                        Some(th),
                        vec![al, const_vn(isa, k - 64, 4)],
                    ));
                } else {
                    let p0 = tmp8(next_u)?;
                    let p1 = tmp8(next_u)?;
                    v.push(mk_op(
                        PcodeOp::IntLeft,
                        Some(p0),
                        vec![ah, const_vn(isa, k, 4)],
                    ));
                    v.push(mk_op(
                        PcodeOp::IntRight,
                        Some(p1),
                        vec![al, const_vn(isa, 64 - k, 4)],
                    ));
                    v.push(mk_op(PcodeOp::IntOr, Some(th), vec![p0, p1]));
                }
            }
            v.push(mk_op(PcodeOp::Copy, Some(dl), vec![tl]));
            v.push(mk_op(PcodeOp::Copy, Some(dh), vec![th]));
            Some(v)
        }
        _ => None,
    }
}

/// Result of directly lowering a 16-byte `Load`, `Store`, or `IntMult` into [`OptOp`]s.
pub(crate) struct Wide16Emit {
    pub(crate) ops: Vec<OptOp>,
    pub(crate) is_load: bool,
    pub(crate) is_store: bool,
}

fn alloc_packed_u64(uniq_end: &mut usize) -> Result<OptDest, &'static str> {
    let aligned = (*uniq_end).saturating_add(7) & !7;
    match u32::try_from(aligned) {
        Ok(off) if off <= (i32::MAX as u32) - 8 => {
            *uniq_end = aligned.saturating_add(8);
            Ok(OptDest::Unique {
                offset: off,
                size: 8,
            })
        }
        Ok(_over) => Err("unique scratch overflow"),
        Err(_err) => Err("unique scratch overflow"),
    }
}

/// Borrowed lowering context for [`try_lower_wide16_op`].
pub(crate) struct Wide16Ctx<'a> {
    pub(crate) isa: &'a IsaInfo,
    pub(crate) comps: &'a [UniqueComponent],
    pub(crate) addr_mask: u64,
    pub(crate) policy: LowerPolicy,
    pub(crate) zero_regs: &'a [Varnode],
}

/// Lowers 16-byte `Load` (`LoadRamPair`), `Store` (`StoreRamPair`), and `IntMult` (`UMulHi` +
/// 64-bit cross terms) directly into [`OptOp`]s for straight-line 64-bit little-endian blocks.
pub(crate) fn try_lower_wide16_op(
    pinst: &PcodeInst,
    ctx: &Wide16Ctx<'_>,
    min_regs: &mut usize,
    uniq_end: &mut usize,
) -> Option<Result<Wide16Emit, &'static str>> {
    let isa = ctx.isa;
    let comps = ctx.comps;
    let policy = ctx.policy;
    let zero_regs = ctx.zero_regs;
    if isa.endian != Endianness::Little || ctx.addr_mask != u64::MAX {
        return None;
    }
    match pinst.op {
        PcodeOp::Load
            if policy.allow_tier2_ext
                && pinst.output.is_some_and(|d| d.size == 16)
                && pinst.inputs.len() == 2 =>
        {
            let Some(space) = pinst.target_space else {
                return Some(Err("Load missing target_space"));
            };
            let wordsize = isa.space(space).map_or(0, |sp| sp.wordsize);
            if space != isa.default_space || wordsize != 1 || pinst.inputs[1].size != 8 {
                return None;
            }
            let dst_vn = pinst.output?;
            if overlaps_any(dst_vn, zero_regs) {
                return Some(Err("wide load into zero register"));
            }
            let Some(SplitVn {
                lo: dl_vn,
                hi: dh_vn,
            }) = split_vn16(dst_vn, isa)
            else {
                return Some(Err("non-scalar dest varnode width"));
            };
            let addr = match map_operand(pinst.inputs[1], isa, comps, min_regs) {
                Ok(v) => v,
                Err(e) => return Some(Err(e)),
            };
            let dst_lo = match map_dest(dl_vn, isa, comps, min_regs) {
                Ok(v) => v,
                Err(e) => return Some(Err(e)),
            };
            let dst_hi = match map_dest(dh_vn, isa, comps, min_regs) {
                Ok(v) => v,
                Err(e) => return Some(Err(e)),
            };
            Some(Ok(Wide16Emit {
                ops: vec![OptOp::LoadRamPair {
                    addr,
                    dst_lo,
                    dst_hi,
                }],
                is_load: true,
                is_store: false,
            }))
        }
        PcodeOp::Store
            if policy.allow_wide_store && pinst.inputs.len() == 3 && pinst.inputs[2].size == 16 =>
        {
            let Some(space) = pinst.target_space else {
                return Some(Err("Store missing target_space"));
            };
            let wordsize = isa.space(space).map_or(0, |sp| sp.wordsize);
            if space != isa.default_space || wordsize != 1 || pinst.inputs[1].size != 8 {
                return None;
            }
            let Some(SplitVn {
                lo: vl_vn,
                hi: vh_vn,
            }) = split_vn16(pinst.inputs[2], isa)
            else {
                return Some(Err("non-scalar store varnode width"));
            };
            let addr = match map_operand(pinst.inputs[1], isa, comps, min_regs) {
                Ok(v) => v,
                Err(e) => return Some(Err(e)),
            };
            let lo = match map_operand(vl_vn, isa, comps, min_regs) {
                Ok(v) => v,
                Err(e) => return Some(Err(e)),
            };
            let hi = match map_operand(vh_vn, isa, comps, min_regs) {
                Ok(v) => v,
                Err(e) => return Some(Err(e)),
            };
            Some(Ok(Wide16Emit {
                ops: vec![OptOp::StoreRamPair { addr, lo, hi }],
                is_load: false,
                is_store: true,
            }))
        }
        PcodeOp::IntMult
            if policy.allow_tier2_ext
                && pinst.output.is_some_and(|d| d.size == 16)
                && pinst.inputs.len() == 2
                && pinst.inputs[0].size == 16
                && pinst.inputs[1].size == 16 =>
        {
            let dst_vn = pinst.output?;
            if overlaps_any(dst_vn, zero_regs) {
                return Some(Err("wide multiply into zero register"));
            }
            let Some(SplitVn {
                lo: dl_vn,
                hi: dh_vn,
            }) = split_vn16(dst_vn, isa)
            else {
                return Some(Err("non-scalar dest varnode width"));
            };
            let Some(SplitVn {
                lo: al_vn,
                hi: ah_vn,
            }) = split_vn16(pinst.inputs[0], isa)
            else {
                return Some(Err("non-scalar operand width"));
            };
            let Some(SplitVn {
                lo: bl_vn,
                hi: bh_vn,
            }) = split_vn16(pinst.inputs[1], isa)
            else {
                return Some(Err("non-scalar operand width"));
            };
            let map_o = |vn: Varnode, mr: &mut usize| -> Result<OptOperand, &'static str> {
                map_operand(vn, isa, comps, mr)
            };
            let al = match map_o(al_vn, min_regs) {
                Ok(v) => v,
                Err(e) => return Some(Err(e)),
            };
            let ah = match map_o(ah_vn, min_regs) {
                Ok(v) => v,
                Err(e) => return Some(Err(e)),
            };
            let bl = match map_o(bl_vn, min_regs) {
                Ok(v) => v,
                Err(e) => return Some(Err(e)),
            };
            let bh = match map_o(bh_vn, min_regs) {
                Ok(v) => v,
                Err(e) => return Some(Err(e)),
            };
            let dl = match map_dest(dl_vn, isa, comps, min_regs) {
                Ok(v) => v,
                Err(e) => return Some(Err(e)),
            };
            let dh = match map_dest(dh_vn, isa, comps, min_regs) {
                Ok(v) => v,
                Err(e) => return Some(Err(e)),
            };
            let (t_lo, t0, t1, t2, t3, t4) = match (
                alloc_packed_u64(uniq_end),
                alloc_packed_u64(uniq_end),
                alloc_packed_u64(uniq_end),
                alloc_packed_u64(uniq_end),
                alloc_packed_u64(uniq_end),
                alloc_packed_u64(uniq_end),
            ) {
                (Ok(a), Ok(b), Ok(c), Ok(d), Ok(e), Ok(f)) => (a, b, c, d, e, f),
                _ => return Some(Err("unique scratch overflow")),
            };
            Some(Ok(Wide16Emit {
                ops: vec![
                    OptOp::Alu {
                        op: PcodeOp::IntMult,
                        dst: t_lo,
                        lhs: al,
                        rhs: Some(bl),
                    },
                    OptOp::UMulHi {
                        dst: t0,
                        lhs: al,
                        rhs: bl,
                    },
                    OptOp::Alu {
                        op: PcodeOp::IntMult,
                        dst: t1,
                        lhs: al,
                        rhs: Some(bh),
                    },
                    OptOp::Alu {
                        op: PcodeOp::IntMult,
                        dst: t2,
                        lhs: ah,
                        rhs: Some(bl),
                    },
                    OptOp::Alu {
                        op: PcodeOp::IntAdd,
                        dst: t3,
                        lhs: t0.as_operand(),
                        rhs: Some(t1.as_operand()),
                    },
                    OptOp::Alu {
                        op: PcodeOp::IntAdd,
                        dst: t4,
                        lhs: t3.as_operand(),
                        rhs: Some(t2.as_operand()),
                    },
                    OptOp::Alu {
                        op: PcodeOp::Copy,
                        dst: dl,
                        lhs: t_lo.as_operand(),
                        rhs: None,
                    },
                    OptOp::Alu {
                        op: PcodeOp::Copy,
                        dst: dh,
                        lhs: t4.as_operand(),
                        rhs: None,
                    },
                ],
                is_load: false,
                is_store: false,
            }))
        }
        _ => None,
    }
}

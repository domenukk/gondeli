//! Expansion of scalar direct `ram[const]` varnodes into explicit `Load`/`Store` ops and
//! adjacent scalar `LoadRam`/`StoreRam` pair coalescing for pre-JIT P-Code optimization.
//!
//! Ghidra `.sla` v4 lowers static and RIP-relative addresses as direct `ram`-space varnodes
//! (e.g. `Copy RAX, ram[0x402000]`) rather than explicit `Load`/`Store` ops. Rewriting them into
//! standard `Load`/`Store` ops before `pack_unique_offsets` keeps them in Tier-1/Tier-2 JIT
//! without duplicating backend code, while single-instruction straight-line load CSE and
//! store-to-load forwarding eliminate redundant TLB lookups and allow read-modify-write ops
//! (such as `add [rip+disp], rax` and `inc [rip+disp]`) to avoid trailing-load bailouts.

pub(crate) mod pair_coalesce;
pub(crate) mod simd_callother;
mod simd_callother_ext;
pub(crate) mod span_coalesce;
pub(crate) mod swar_coalesce;
mod swar_pack;
#[cfg(test)]
mod tests;
pub(crate) mod wide16;

#[cfg(test)]
pub(crate) use pair_coalesce::coalesce_adjacent_ram_pairs;
pub(crate) use pair_coalesce::coalesce_adjacent_ram_pairs_ext;

use gndli_core::{AddressSpaceKind, Varnode};
use gndli_sleigh::{IsaInfo, PcodeInst, PcodeOp};

use crate::pcode_opt::is_scalar_size;

/// First input index carrying a value operand (rather than a branch target, space ID, or userop ID).
const fn first_value_input_index(op: PcodeOp) -> usize {
    match op {
        PcodeOp::Load
        | PcodeOp::Store
        | PcodeOp::Branch
        | PcodeOp::CBranch
        | PcodeOp::Call
        | PcodeOp::CallOther => 1,
        _ => 0,
    }
}

struct RelBranchPatch {
    new_op_idx: usize,
    orig_target_idx: usize,
}

struct TrailingRamStore {
    dst: Varnode,
    tmp: Varnode,
}

#[derive(Clone, Copy)]
struct CachedRamSlot {
    addr: u64,
    size: u32,
    val: Varnode,
}

fn ranges_overlap(a_start: u64, a_len: u32, b_start: u64, b_len: u32) -> bool {
    let a_end = a_start.saturating_add(u64::from(a_len));
    let b_end = b_start.saturating_add(u64::from(b_len));
    a_start < b_end && b_start < a_end
}

pub(super) fn varnodes_overlap(a: Varnode, b: Varnode) -> bool {
    a.space == b.space && ranges_overlap(a.offset, a.size, b.offset, b.size)
}

fn overlaps_any_vn(vn: Varnode, set: &[Varnode]) -> bool {
    set.iter().any(|&other| varnodes_overlap(vn, other))
}

pub(super) fn is_const_space(isa: &IsaInfo, vn: Varnode) -> bool {
    vn.space == isa.const_space
        || isa
            .space(vn.space)
            .is_some_and(|sp| sp.kind == AddressSpaceKind::Constant)
}

pub(super) fn resolve_rel_target(
    orig_idx: usize,
    op_count: usize,
    target_vn: Varnode,
) -> Result<usize, &'static str> {
    let bits = target_vn.size.clamp(1, 8) * 8;
    let delta = if bits == 64 {
        target_vn.offset as i64
    } else {
        let shift = 64 - bits;
        ((target_vn.offset << shift) as i64) >> shift
    };
    let resolved = i128::from(orig_idx as u64) + i128::from(delta);
    if resolved <= i128::from(orig_idx as u64) || resolved > i128::from(op_count as u64) {
        return Err("backward or out-of-range intra-op branch");
    }
    Ok(resolved as usize)
}

pub(super) fn alloc_temp(
    isa: &IsaInfo,
    cursor: &mut u64,
    size: u32,
) -> Result<Varnode, &'static str> {
    let aligned = cursor
        .checked_add(7)
        .map(|v| v & !7)
        .ok_or("direct ram temp overflow")?;
    let stride = u64::from(size)
        .checked_add(7)
        .map(|v| v & !7)
        .ok_or("direct ram temp overflow")?;
    *cursor = aligned
        .checked_add(stride)
        .ok_or("direct ram temp overflow")?;
    Ok(Varnode {
        space: isa.unique_space,
        offset: aligned,
        size,
    })
}

fn record_ram_slot(known: &mut Vec<CachedRamSlot>, addr: u64, size: u32, val: Varnode) {
    known.retain(|slot| !ranges_overlap(slot.addr, slot.size, addr, size));
    known.push(CachedRamSlot { addr, size, val });
}

fn lookup_ram_slot(known: &[CachedRamSlot], addr: u64, size: u32) -> Option<Varnode> {
    known
        .iter()
        .find(|slot| slot.addr == addr && slot.size == size)
        .map(|slot| slot.val)
}

/// Rewrites scalar direct `ram[const]` operands/outputs into explicit `Load`/`Store` ops backed by
/// fresh `unique` slots, performing intra-instruction straight-line load CSE / store forwarding
/// and remapping intra-instruction relative branch deltas. Returns `Ok(None)` without allocating
/// when no direct `ram` value varnode is present.
pub(crate) fn expand_direct_ram_ops(
    ops: &[PcodeInst],
    isa: &IsaInfo,
    addr_mask: u64,
    zero_regs: &[Varnode],
) -> Result<Option<Vec<PcodeInst>>, &'static str> {
    let ram = isa.default_space;
    let is_byte_ram = isa
        .space(ram)
        .is_some_and(|sp| sp.kind == AddressSpaceKind::Ram && sp.wordsize == 1);
    if !is_byte_ram {
        return Ok(None);
    }
    let has_direct_ram = ops.iter().any(|inst| {
        inst.output.is_some_and(|vn| vn.space == ram)
            || inst
                .inputs
                .iter()
                .skip(first_value_input_index(inst.op))
                .any(|vn| vn.space == ram)
    });
    if !has_direct_ram {
        return Ok(None);
    }

    let mut next_unique: u64 = 0;
    let mut is_branch_target = vec![false; ops.len() + 1];
    for (orig_idx, inst) in ops.iter().enumerate() {
        for vn in inst.output.into_iter().chain(inst.inputs.iter().copied()) {
            if vn.space == isa.unique_space {
                let end = vn
                    .offset
                    .checked_add(u64::from(vn.size))
                    .ok_or("unique scratch overflow")?;
                next_unique = next_unique.max(end);
            }
        }
        if matches!(inst.op, PcodeOp::Branch | PcodeOp::CBranch)
            && let Some(&target_vn) = inst.inputs.first()
            && is_const_space(isa, target_vn)
        {
            let target = resolve_rel_target(orig_idx, ops.len(), target_vn)?;
            is_branch_target[target] = true;
        }
    }

    let space_vn = Varnode {
        space: isa.const_space,
        offset: u64::from(ram.0),
        size: 8,
    };
    let make_addr_vn = |addr: u64| Varnode {
        space: isa.const_space,
        offset: addr,
        size: 8,
    };

    let mut out = Vec::with_capacity(ops.len() + 2);
    let mut orig_to_new = Vec::with_capacity(ops.len() + 1);
    let mut rel_patches: Vec<RelBranchPatch> = Vec::new();
    let mut known: Vec<CachedRamSlot> = Vec::new();

    for (orig_idx, inst) in ops.iter().enumerate() {
        if is_branch_target[orig_idx] {
            known.clear();
        }
        orig_to_new.push(out.len());

        if inst.op == PcodeOp::Copy
            && inst.inputs.len() == 1
            && let Some(dst_vn) = inst.output
        {
            let src_vn = inst.inputs[0];
            if src_vn.size == dst_vn.size {
                if src_vn.space == ram && dst_vn.space != ram {
                    let ok_sz = is_scalar_size(src_vn.size)
                        || (isa.endian == gndli_core::Endianness::Little && src_vn.size == 16);
                    if !ok_sz {
                        return Err("non-scalar direct ram varnode");
                    }
                    let src_addr = src_vn.offset & addr_mask;
                    let cached = lookup_ram_slot(&known, src_addr, src_vn.size);
                    if let Some(val) = cached {
                        if val != dst_vn {
                            out.push(PcodeInst {
                                op: PcodeOp::Copy,
                                output: Some(dst_vn),
                                inputs: vec![val],
                                target_space: None,
                                user_op: None,
                            });
                        }
                    } else {
                        out.push(PcodeInst {
                            op: PcodeOp::Load,
                            output: Some(dst_vn),
                            inputs: vec![space_vn, make_addr_vn(src_addr)],
                            target_space: Some(ram),
                            user_op: None,
                        });
                    }
                    known.retain(|slot| !varnodes_overlap(slot.val, dst_vn));
                    let keep_cached = cached.is_some_and(|val| !varnodes_overlap(val, dst_vn));
                    if !keep_cached && !overlaps_any_vn(dst_vn, zero_regs) {
                        record_ram_slot(&mut known, src_addr, src_vn.size, dst_vn);
                    }
                    continue;
                }
                if dst_vn.space == ram && src_vn.space != ram {
                    let ok_sz = is_scalar_size(dst_vn.size)
                        || (isa.endian == gndli_core::Endianness::Little && dst_vn.size == 16);
                    if !ok_sz {
                        return Err("non-scalar direct ram varnode");
                    }
                    let dst_addr = dst_vn.offset & addr_mask;
                    out.push(PcodeInst {
                        op: PcodeOp::Store,
                        output: None,
                        inputs: vec![space_vn, make_addr_vn(dst_addr), src_vn],
                        target_space: Some(ram),
                        user_op: None,
                    });
                    record_ram_slot(&mut known, dst_addr, dst_vn.size, src_vn);
                    continue;
                }
                if src_vn.space == ram && dst_vn.space == ram {
                    let ok_sz = is_scalar_size(src_vn.size)
                        || (isa.endian == gndli_core::Endianness::Little && src_vn.size == 16);
                    if !ok_sz {
                        return Err("non-scalar direct ram varnode");
                    }
                    let src_addr = src_vn.offset & addr_mask;
                    let dst_addr = dst_vn.offset & addr_mask;
                    let val = match lookup_ram_slot(&known, src_addr, src_vn.size) {
                        Some(cached) => cached,
                        None => {
                            let tmp = alloc_temp(isa, &mut next_unique, src_vn.size)?;
                            out.push(PcodeInst {
                                op: PcodeOp::Load,
                                output: Some(tmp),
                                inputs: vec![space_vn, make_addr_vn(src_addr)],
                                target_space: Some(ram),
                                user_op: None,
                            });
                            record_ram_slot(&mut known, src_addr, src_vn.size, tmp);
                            tmp
                        }
                    };
                    out.push(PcodeInst {
                        op: PcodeOp::Store,
                        output: None,
                        inputs: vec![space_vn, make_addr_vn(dst_addr), val],
                        target_space: Some(ram),
                        user_op: None,
                    });
                    record_ram_slot(&mut known, dst_addr, dst_vn.size, val);
                    continue;
                }
            }
        }

        let first_val = first_value_input_index(inst.op);
        let mut new_inputs = inst.inputs.clone();
        for inp in new_inputs.iter_mut().skip(first_val) {
            if inp.space == ram {
                let ok_sz = is_scalar_size(inp.size)
                    || (isa.endian == gndli_core::Endianness::Little && inp.size == 16);
                if !ok_sz {
                    return Err("non-scalar direct ram varnode");
                }
                let addr = inp.offset & addr_mask;
                if let Some(cached) = lookup_ram_slot(&known, addr, inp.size) {
                    *inp = cached;
                } else {
                    let tmp = alloc_temp(isa, &mut next_unique, inp.size)?;
                    out.push(PcodeInst {
                        op: PcodeOp::Load,
                        output: Some(tmp),
                        inputs: vec![space_vn, make_addr_vn(addr)],
                        target_space: Some(ram),
                        user_op: None,
                    });
                    record_ram_slot(&mut known, addr, inp.size, tmp);
                    *inp = tmp;
                }
            }
        }

        let mut trailing_store: Option<TrailingRamStore> = None;
        let new_output = match inst.output {
            Some(dst_vn) if dst_vn.space == ram => {
                if !is_scalar_size(dst_vn.size) {
                    return Err("non-scalar direct ram varnode");
                }
                let tmp = alloc_temp(isa, &mut next_unique, dst_vn.size)?;
                trailing_store = Some(TrailingRamStore { dst: dst_vn, tmp });
                Some(tmp)
            }
            other => other,
        };

        let main_idx = out.len();
        if matches!(inst.op, PcodeOp::Branch | PcodeOp::CBranch)
            && let Some(&target_vn) = new_inputs.first()
            && is_const_space(isa, target_vn)
        {
            let target = resolve_rel_target(orig_idx, ops.len(), target_vn)?;
            rel_patches.push(RelBranchPatch {
                new_op_idx: main_idx,
                orig_target_idx: target,
            });
        }

        out.push(PcodeInst {
            op: inst.op,
            output: new_output,
            inputs: new_inputs,
            target_space: inst.target_space,
            user_op: inst.user_op,
        });

        if matches!(
            inst.op,
            PcodeOp::Store | PcodeOp::CallOther | PcodeOp::Branch
        ) {
            known.clear();
        } else if let Some(out_vn) = new_output {
            known.retain(|slot| !varnodes_overlap(slot.val, out_vn));
        }

        if let Some(store) = trailing_store {
            let dst_addr = store.dst.offset & addr_mask;
            out.push(PcodeInst {
                op: PcodeOp::Store,
                output: None,
                inputs: vec![space_vn, make_addr_vn(dst_addr), store.tmp],
                target_space: Some(ram),
                user_op: None,
            });
            record_ram_slot(&mut known, dst_addr, store.dst.size, store.tmp);
        }
    }
    orig_to_new.push(out.len());

    for patch in rel_patches {
        let new_delta = (orig_to_new[patch.orig_target_idx] as i64) - (patch.new_op_idx as i64);
        out[patch.new_op_idx].inputs[0] = Varnode {
            space: isa.const_space,
            offset: new_delta as u64,
            size: 8,
        };
    }

    Ok(Some(out))
}

fn a64_excl_load_width(mnem: &str) -> Option<u8> {
    if mnem.eq_ignore_ascii_case("ldxr") || mnem.eq_ignore_ascii_case("ldaxr") {
        Some(4)
    } else if mnem.eq_ignore_ascii_case("ldxrb") || mnem.eq_ignore_ascii_case("ldaxrb") {
        Some(1)
    } else if mnem.eq_ignore_ascii_case("ldxrh") || mnem.eq_ignore_ascii_case("ldaxrh") {
        Some(2)
    } else {
        None
    }
}

fn a64_excl_store_width(mnem: &str) -> Option<u8> {
    if mnem.eq_ignore_ascii_case("stxr") || mnem.eq_ignore_ascii_case("stlxr") {
        Some(4)
    } else if mnem.eq_ignore_ascii_case("stxrb") || mnem.eq_ignore_ascii_case("stlxrb") {
        Some(1)
    } else if mnem.eq_ignore_ascii_case("stxrh") || mnem.eq_ignore_ascii_case("stlxrh") {
        Some(2)
    } else {
        None
    }
}

/// Identifies straight-line single-vCPU AArch64 `ldxr`/`ldaxr` .. pure-ALU .. `stxr`/`stlxr`
/// pairs sharing an unmodified 8-byte base register inside `insts` (no breakpoints, branches,
/// loads, stores, divisions, or other `CALLOTHER`s between them).
///
/// Returns `(paired_load_mask, paired_store_mask)` indexed by instruction position in `insts`.
pub(crate) fn find_paired_a64_exclusives_decoded<T: AsRef<gndli_sleigh::DecodedInst>>(
    insts: &[T],
    isa: &IsaInfo,
) -> Option<(Vec<bool>, Vec<bool>)> {
    let n = insts.len();
    if isa.arch != gndli_core::ArchId::Aarch64 || n < 2 {
        return None;
    }
    if !insts
        .iter()
        .any(|item| a64_excl_load_width(&item.as_ref().mnemonic).is_some())
    {
        return None;
    }
    let mut loads = vec![false; n];
    let mut stores = vec![false; n];
    let ram = isa.default_space;
    let reg = isa.register_space;
    let mut i = 0usize;
    while i + 1 < n {
        let dec_i = insts[i].as_ref();
        let Some(lw) = a64_excl_load_width(&dec_i.mnemonic) else {
            i += 1;
            continue;
        };
        if dec_i.delay_slot_bytes != 0 || !dec_i.context_commits.is_empty() {
            i += 1;
            continue;
        }
        let mut rn_opt: Option<(Varnode, u32)> = None;
        let mut load_ok = true;
        for op in &dec_i.ops {
            match op.op {
                PcodeOp::Load if op.target_space == Some(ram) => {
                    let (Some(&ptr), Some(out)) = (op.inputs.get(1), op.output) else {
                        load_ok = false;
                        break;
                    };
                    if ptr.space != reg || ptr.size != 8 || rn_opt.is_some() {
                        load_ok = false;
                        break;
                    }
                    rn_opt = Some((ptr, out.size));
                }
                PcodeOp::Store
                | PcodeOp::Load
                | PcodeOp::CallOther
                | PcodeOp::Branch
                | PcodeOp::CBranch
                | PcodeOp::BranchInd
                | PcodeOp::Call
                | PcodeOp::CallInd
                | PcodeOp::Return => {
                    load_ok = false;
                    break;
                }
                _ => {}
            }
        }
        let Some((rn, load_bytes)) = rn_opt.filter(|_| load_ok) else {
            i += 1;
            continue;
        };
        if dec_i
            .ops
            .iter()
            .any(|o| o.output.is_some_and(|out| varnodes_overlap(out, rn)))
        {
            i += 1;
            continue;
        }
        // Scan forward for a matching `stxr`/`stlxr` on the same unmodified `rn`.
        let mut matched: Option<usize> = None;
        for (j, lifted_j) in insts.iter().enumerate().skip(i + 1) {
            let dec_j = lifted_j.as_ref();
            if dec_j.delay_slot_bytes != 0
                || !dec_j.context_commits.is_empty()
                || dec_j.next_context != dec_i.next_context
            {
                break;
            }
            if let Some(sw) = a64_excl_store_width(&dec_j.mnemonic) {
                if sw == lw && is_matching_a64_stxr(&dec_j.ops, isa, rn, load_bytes) {
                    matched = Some(j);
                }
                break;
            }
            let pure_no_clobber = dec_j.ops.iter().all(|o| {
                !matches!(
                    o.op,
                    PcodeOp::Load
                        | PcodeOp::Store
                        | PcodeOp::CallOther
                        | PcodeOp::Branch
                        | PcodeOp::CBranch
                        | PcodeOp::BranchInd
                        | PcodeOp::Call
                        | PcodeOp::CallInd
                        | PcodeOp::Return
                        | PcodeOp::IntDiv
                        | PcodeOp::IntSDiv
                        | PcodeOp::IntRem
                        | PcodeOp::IntSRem
                ) && o.output.is_none_or(|out| {
                    matches!(out.size, 1 | 2 | 4 | 8) && !varnodes_overlap(out, rn)
                }) && o.inputs.iter().all(|inp| matches!(inp.size, 1 | 2 | 4 | 8))
            });
            if !pure_no_clobber {
                break;
            }
        }
        if let Some(j) = matched {
            loads[i] = true;
            stores[j] = true;
            i = j + 1;
        } else {
            i += 1;
        }
    }
    Some((loads, stores))
}

fn is_matching_a64_stxr(ops: &[PcodeInst], isa: &IsaInfo, rn: Varnode, load_bytes: u32) -> bool {
    let mut pass_cnt = 0usize;
    let mut status_cnt = 0usize;
    let mut store_cnt = 0usize;
    for op in ops {
        match op.op {
            PcodeOp::CallOther => {
                let uid = op.user_op.or_else(|| {
                    op.inputs
                        .first()
                        .map(|v| gndli_sleigh::UserOpId(v.offset as u32))
                });
                match uid.and_then(|u| isa.user_op_name(u)) {
                    Some("ExclusiveMonitorPass") => {
                        if op.inputs.get(1) != Some(&rn) || op.output.is_none() {
                            return false;
                        }
                        pass_cnt += 1;
                    }
                    Some("ExclusiveMonitorsStatus") => {
                        if op.output.is_none() || store_cnt != 1 {
                            return false;
                        }
                        status_cnt += 1;
                    }
                    _ => return false,
                }
            }
            PcodeOp::Store => {
                if op.target_space != Some(isa.default_space)
                    || op.inputs.get(1) != Some(&rn)
                    || op.inputs.get(2).is_none_or(|v| v.size != load_bytes)
                    || pass_cnt != 1
                {
                    return false;
                }
                store_cnt += 1;
            }
            PcodeOp::Load
            | PcodeOp::Call
            | PcodeOp::CallInd
            | PcodeOp::BranchInd
            | PcodeOp::Return => {
                return false;
            }
            _ => {}
        }
    }
    pass_cnt == 1 && status_cnt == 1 && store_cnt == 1
}

/// Replaces `ExclusiveMonitorPass` with `1` and `ExclusiveMonitorsStatus` with `0` for a
/// verified straight-line paired AArch64 `stxr`/`stlxr`.
pub(crate) fn rewrite_paired_a64_stxr(ops: &[PcodeInst], isa: &IsaInfo) -> Vec<PcodeInst> {
    ops.iter()
        .map(|op| {
            if op.op == PcodeOp::CallOther
                && let Some(out) = op.output
            {
                let uid = op.user_op.or_else(|| {
                    op.inputs
                        .first()
                        .map(|v| gndli_sleigh::UserOpId(v.offset as u32))
                });
                if let Some(name) = uid.and_then(|u| isa.user_op_name(u)) {
                    let val = if name == "ExclusiveMonitorPass" {
                        Some(1u64)
                    } else if name == "ExclusiveMonitorsStatus" {
                        Some(0u64)
                    } else {
                        None
                    };
                    if let Some(v) = val {
                        return PcodeInst {
                            op: PcodeOp::Copy,
                            output: Some(out),
                            inputs: vec![Varnode {
                                space: isa.const_space,
                                offset: v,
                                size: out.size,
                            }],
                            target_space: None,
                            user_op: None,
                        };
                    }
                }
            }
            op.clone()
        })
        .collect()
}

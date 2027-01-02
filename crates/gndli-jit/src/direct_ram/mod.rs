//! Expansion of scalar direct `ram[const]` varnodes into explicit `Load`/`Store` ops and
//! adjacent scalar `LoadRam`/`StoreRam` pair coalescing for pre-JIT P-Code optimization.
//!
//! Ghidra `.sla` v4 lowers static and RIP-relative addresses as direct `ram`-space varnodes
//! (e.g. `Copy RAX, ram[0x402000]`) rather than explicit `Load`/`Store` ops. Rewriting them into
//! standard `Load`/`Store` ops before `pack_unique_offsets` keeps them in Tier-1/Tier-2 JIT
//! without duplicating backend code, while single-instruction straight-line load CSE and
//! store-to-load forwarding eliminate redundant TLB lookups and allow read-modify-write ops
//! (such as `add [rip+disp], rax` and `inc [rip+disp]`) to avoid trailing-load bailouts.

pub(crate) mod a64_neon_int;
mod a64_neon_mem;
pub(crate) mod fp_callother;
pub(crate) mod pair_coalesce;
mod rv_fp_callother;
pub(crate) mod rvv_callother;
pub(crate) mod simd_callother;
mod simd_callother_ext;
pub(crate) mod span_coalesce;
pub(crate) mod swar_coalesce;
mod swar_pack;
pub mod sysreg_fast;
#[cfg(test)]
mod tests;
pub(crate) mod wide16;
mod x86_avx_callother;
mod x86_avx_extra;
pub(crate) mod x86_avx_int;
mod x86_fp_callother;
mod x86_fp_lower;
pub(crate) mod x86_gather_lower;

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

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExclKind {
    A64Single(u8),
    A64Pair,
    RvSingle(u8),
}

const MAX_EXCL_GAP_INSNS: usize = 12;
const MAX_EXCL_EARLY_EXITS: usize = 2;

#[inline]
fn starts_with_ci(s: &str, prefix: &str) -> bool {
    s.len() >= prefix.len()
        && s.is_char_boundary(prefix.len())
        && s[..prefix.len()].eq_ignore_ascii_case(prefix)
}

fn excl_load_kind(arch: gndli_core::ArchId, mnem: &str) -> Option<ExclKind> {
    match arch {
        gndli_core::ArchId::Aarch64 => {
            if mnem.eq_ignore_ascii_case("ldxr") || mnem.eq_ignore_ascii_case("ldaxr") {
                Some(ExclKind::A64Single(4))
            } else if mnem.eq_ignore_ascii_case("ldxrb") || mnem.eq_ignore_ascii_case("ldaxrb") {
                Some(ExclKind::A64Single(1))
            } else if mnem.eq_ignore_ascii_case("ldxrh") || mnem.eq_ignore_ascii_case("ldaxrh") {
                Some(ExclKind::A64Single(2))
            } else if mnem.eq_ignore_ascii_case("ldxp") || mnem.eq_ignore_ascii_case("ldaxp") {
                Some(ExclKind::A64Pair)
            } else {
                None
            }
        }
        gndli_core::ArchId::Riscv64 => {
            if starts_with_ci(mnem, "lr.w") {
                Some(ExclKind::RvSingle(4))
            } else if starts_with_ci(mnem, "lr.d") {
                Some(ExclKind::RvSingle(8))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn excl_store_kind(arch: gndli_core::ArchId, mnem: &str) -> Option<ExclKind> {
    match arch {
        gndli_core::ArchId::Aarch64 => {
            if mnem.eq_ignore_ascii_case("stxr") || mnem.eq_ignore_ascii_case("stlxr") {
                Some(ExclKind::A64Single(4))
            } else if mnem.eq_ignore_ascii_case("stxrb") || mnem.eq_ignore_ascii_case("stlxrb") {
                Some(ExclKind::A64Single(1))
            } else if mnem.eq_ignore_ascii_case("stxrh") || mnem.eq_ignore_ascii_case("stlxrh") {
                Some(ExclKind::A64Single(2))
            } else if mnem.eq_ignore_ascii_case("stxp") || mnem.eq_ignore_ascii_case("stlxp") {
                Some(ExclKind::A64Pair)
            } else {
                None
            }
        }
        gndli_core::ArchId::Riscv64 => {
            if starts_with_ci(mnem, "sc.w") {
                Some(ExclKind::RvSingle(4))
            } else if starts_with_ci(mnem, "sc.d") {
                Some(ExclKind::RvSingle(8))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn extract_excl_load_base(
    ops: &[PcodeInst],
    isa: &IsaInfo,
    kind: ExclKind,
) -> Option<(Varnode, u32)> {
    let ram = isa.default_space;
    let reg = isa.register_space;
    let mut reg_aliases: [(Varnode, Varnode); 4] = [(
        Varnode {
            space: isa.const_space,
            offset: 0,
            size: 0,
        },
        Varnode {
            space: isa.const_space,
            offset: 0,
            size: 0,
        },
    ); 4];
    let mut alias_len = 0usize;
    let mut rn_opt: Option<Varnode> = None;
    let mut elem_bytes: u32 = 0;
    let mut load_cnt = 0usize;
    let mut addr2_vn: Option<Varnode> = None;

    for op in ops {
        match op.op {
            PcodeOp::Copy => {
                if let (Some(out), Some(&inp)) = (op.output, op.inputs.first())
                    && out.space == isa.unique_space
                    && inp.space == reg
                    && inp.size == 8
                    && out.size == 8
                    && alias_len < reg_aliases.len()
                {
                    reg_aliases[alias_len] = (out, inp);
                    alias_len += 1;
                }
            }
            PcodeOp::IntAdd if kind == ExclKind::A64Pair => {
                if let (Some(out), Some(&a), Some(&b), Some(rn)) =
                    (op.output, op.inputs.first(), op.inputs.get(1), rn_opt)
                    && out.space == isa.unique_space
                    && out.size == 8
                    && elem_bytes > 0
                {
                    let a_is_rn = a == rn
                        || reg_aliases[..alias_len]
                            .iter()
                            .any(|&(u, r)| u == a && r == rn);
                    if a_is_rn && is_const_space(isa, b) && b.offset == u64::from(elem_bytes) {
                        addr2_vn = Some(out);
                    }
                }
            }
            PcodeOp::Load if op.target_space == Some(ram) => {
                let (Some(&ptr), Some(out)) = (op.inputs.get(1), op.output) else {
                    return None;
                };
                if load_cnt == 0 {
                    let base = if ptr.space == reg && ptr.size == 8 {
                        ptr
                    } else if let Some(&(_, r)) =
                        reg_aliases[..alias_len].iter().find(|&&(u, _)| u == ptr)
                    {
                        r
                    } else {
                        return None;
                    };
                    if let ExclKind::RvSingle(w) = kind
                        && out.size != u32::from(w)
                    {
                        return None;
                    }
                    if kind == ExclKind::A64Pair && !matches!(out.size, 4 | 8) {
                        return None;
                    }
                    rn_opt = Some(base);
                    elem_bytes = out.size;
                    load_cnt = 1;
                } else if kind == ExclKind::A64Pair && load_cnt == 1 {
                    if Some(ptr) != addr2_vn || out.size != elem_bytes {
                        return None;
                    }
                    load_cnt = 2;
                } else {
                    return None;
                }
            }
            PcodeOp::Store
            | PcodeOp::Load
            | PcodeOp::CallOther
            | PcodeOp::Branch
            | PcodeOp::CBranch
            | PcodeOp::BranchInd
            | PcodeOp::Call
            | PcodeOp::CallInd
            | PcodeOp::Return => return None,
            _ => {}
        }
    }
    let expected_loads = if kind == ExclKind::A64Pair { 2 } else { 1 };
    let rn = rn_opt?;
    if load_cnt != expected_loads {
        return None;
    }
    if ops
        .iter()
        .any(|o| o.output.is_some_and(|out| varnodes_overlap(out, rn)))
    {
        return None;
    }
    Some((rn, elem_bytes))
}

#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct A64ExclEarlyExit {
    pub(crate) ld_pc: u64,
    pub(crate) cbranch_pc: u64,
    pub(crate) rn_offset: u64,
    pub(crate) addr_delta: u64,
    pub(crate) excl_size: u64,
}

fn is_valid_intervening_inst(
    dec: &gndli_sleigh::DecodedInst,
    isa: &IsaInfo,
    rn: Varnode,
    forbidden_writes: &[Varnode],
    early_exits: &mut [(u64, u64); MAX_EXCL_EARLY_EXITS],
    early_exit_len: &mut usize,
) -> bool {
    let op_count = dec.ops.len();
    let inst_next = dec.fallthrough_addr().offset;
    let mut has_ext_cbranch = false;
    let mut writes_non_unique = false;
    for (op_idx, o) in dec.ops.iter().enumerate() {
        match o.op {
            PcodeOp::Load
            | PcodeOp::Store
            | PcodeOp::CallOther
            | PcodeOp::BranchInd
            | PcodeOp::Call
            | PcodeOp::CallInd
            | PcodeOp::Return
            | PcodeOp::IntDiv
            | PcodeOp::IntSDiv
            | PcodeOp::IntRem
            | PcodeOp::IntSRem => return false,
            PcodeOp::Branch => {
                let Some(&target) = o.inputs.first() else {
                    return false;
                };
                let intra = (is_const_space(isa, target)
                    && resolve_rel_target(op_idx, op_count, target).is_ok())
                    || (op_idx + 1 < op_count
                        && target.space == dec.addr.space
                        && target.offset == inst_next);
                if !intra {
                    return false;
                }
            }
            PcodeOp::CBranch => {
                let Some(&target) = o.inputs.first() else {
                    return false;
                };
                let Some(&cond) = o.inputs.get(1) else {
                    return false;
                };
                if !matches!(cond.size, 1 | 2 | 4 | 8) {
                    return false;
                }
                let intra = (is_const_space(isa, target)
                    && resolve_rel_target(op_idx, op_count, target).is_ok())
                    || (op_idx + 1 < op_count
                        && target.space == dec.addr.space
                        && target.offset == inst_next);
                if !intra {
                    if op_idx + 1 != op_count
                        || target.space != dec.addr.space
                        || *early_exit_len >= MAX_EXCL_EARLY_EXITS
                    {
                        return false;
                    }
                    has_ext_cbranch = true;
                    early_exits[*early_exit_len] = (dec.addr.offset, target.offset);
                    *early_exit_len += 1;
                }
            }
            _ => {
                if let Some(out) = o.output {
                    if !matches!(out.size, 1 | 2 | 4 | 8)
                        || varnodes_overlap(out, rn)
                        || overlaps_any_vn(out, forbidden_writes)
                    {
                        return false;
                    }
                    if out.space != isa.unique_space {
                        writes_non_unique = true;
                    }
                }
                if !o.inputs.iter().all(|inp| matches!(inp.size, 1 | 2 | 4 | 8)) {
                    return false;
                }
            }
        }
    }
    !(isa.arch == gndli_core::ArchId::Aarch64 && has_ext_cbranch && writes_non_unique)
}

/// Returns `true` when `dec` is a pure AArch64 early-exit conditional branch (no memory/div/
/// callother ops, writes only `unique` temporaries, and ends in an external `CBranch`).
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
pub(crate) fn is_pure_a64_early_exit_cbranch(
    dec: &gndli_sleigh::DecodedInst,
    isa: &IsaInfo,
) -> bool {
    if isa.arch != gndli_core::ArchId::Aarch64 || dec.ops.is_empty() {
        return false;
    }
    let dummy_rn = Varnode {
        space: isa.const_space,
        offset: 0,
        size: 0,
    };
    let mut exits = [(0u64, 0u64); MAX_EXCL_EARLY_EXITS];
    let mut exit_len = 0usize;
    is_valid_intervening_inst(dec, isa, dummy_rn, &[], &mut exits, &mut exit_len) && exit_len == 1
}

/// Extracts `(rn_offset, addr_delta, excl_size)` for a single AArch64 exclusive load instruction,
/// matching `gndli-emu`'s `ExclusiveMonitor::reserve` semantics (`ld{a}xp` reserves at
/// `rn + elem_bytes` of width `elem_bytes`; single `ld{a}xr*` reserves at `rn` of `load_bytes`).
#[cfg(all(feature = "cit-runtime", not(target_family = "wasm")))]
pub(crate) fn a64_excl_load_info(
    dec: &gndli_sleigh::DecodedInst,
    isa: &IsaInfo,
) -> Option<(u64, u64, u64)> {
    if isa.arch != gndli_core::ArchId::Aarch64
        || dec.delay_slot_bytes != 0
        || !dec.context_commits.is_empty()
    {
        return None;
    }
    let kind = excl_load_kind(isa.arch, &dec.mnemonic)?;
    let (rn, load_bytes) = extract_excl_load_base(&dec.ops, isa, kind)?;
    let addr_delta = if kind == ExclKind::A64Pair {
        u64::from(load_bytes)
    } else {
        0
    };
    Some((rn.offset, addr_delta, u64::from(load_bytes)))
}

fn scan_paired_exclusives_decoded<T: AsRef<gndli_sleigh::DecodedInst>, F>(
    insts: &[T],
    isa: &IsaInfo,
    mut on_pair: F,
) -> bool
where
    F: FnMut(usize, usize, ExclKind, Varnode, u32, &[(u64, u64)]),
{
    let n = insts.len();
    if !matches!(
        isa.arch,
        gndli_core::ArchId::Aarch64 | gndli_core::ArchId::Riscv64
    ) || n < 2
    {
        return false;
    }
    if !insts
        .iter()
        .any(|item| excl_load_kind(isa.arch, &item.as_ref().mnemonic).is_some())
    {
        return false;
    }
    let dummy_vn = Varnode {
        space: isa.const_space,
        offset: 0,
        size: 0,
    };
    let mut rv_reserve = [dummy_vn; 3];
    let mut rv_reserve_len = 0usize;
    if isa.arch == gndli_core::ArchId::Riscv64 {
        for name in ["RESERVE", "RESERVE_ADDRESS", "RESERVE_LENGTH"] {
            if let Some(vn) = isa.registers.varnode_by_name(name)
                && rv_reserve_len < rv_reserve.len()
            {
                rv_reserve[rv_reserve_len] = vn;
                rv_reserve_len += 1;
            }
        }
    }
    let forbidden_writes = &rv_reserve[..rv_reserve_len];
    let mut i = 0usize;
    while i + 1 < n {
        let dec_i = insts[i].as_ref();
        let Some(kind) = excl_load_kind(isa.arch, &dec_i.mnemonic) else {
            i += 1;
            continue;
        };
        if dec_i.delay_slot_bytes != 0 || !dec_i.context_commits.is_empty() {
            i += 1;
            continue;
        }
        let Some((rn, load_bytes)) = extract_excl_load_base(&dec_i.ops, isa, kind) else {
            i += 1;
            continue;
        };
        let mut matched: Option<usize> = None;
        let mut early_exits = [(0u64, 0u64); MAX_EXCL_EARLY_EXITS];
        let mut early_exit_len = 0usize;
        let scan_end = (i + 1 + MAX_EXCL_GAP_INSNS).min(n);
        for (j, lifted_j) in insts.iter().enumerate().take(scan_end).skip(i + 1) {
            let dec_j = lifted_j.as_ref();
            if dec_j.delay_slot_bytes != 0
                || !dec_j.context_commits.is_empty()
                || dec_j.next_context != dec_i.next_context
            {
                break;
            }
            if let Some(skind) = excl_store_kind(isa.arch, &dec_j.mnemonic) {
                let store_ok = skind == kind
                    && match kind {
                        ExclKind::A64Single(_) => {
                            is_matching_a64_stxr(&dec_j.ops, isa, rn, load_bytes)
                        }
                        ExclKind::A64Pair => is_matching_a64_stxp(&dec_j.ops, isa, rn, load_bytes),
                        ExclKind::RvSingle(_) => is_matching_rv_sc(&dec_j.ops, isa, rn, load_bytes),
                    };
                if store_ok {
                    let pair_start = dec_i.addr.offset;
                    let pair_end = dec_j.fallthrough_addr().offset;
                    let exits_outside = early_exits[..early_exit_len]
                        .iter()
                        .all(|&(_, target_pc)| target_pc < pair_start || target_pc >= pair_end);
                    if exits_outside {
                        matched = Some(j);
                    }
                }
                break;
            }
            if excl_load_kind(isa.arch, &dec_j.mnemonic).is_some() {
                break;
            }
            if !is_valid_intervening_inst(
                dec_j,
                isa,
                rn,
                forbidden_writes,
                &mut early_exits,
                &mut early_exit_len,
            ) {
                break;
            }
        }
        if let Some(j) = matched {
            on_pair(i, j, kind, rn, load_bytes, &early_exits[..early_exit_len]);
            i = j + 1;
        } else {
            i += 1;
        }
    }
    true
}

/// Identifies single-vCPU AArch64 (`ldxr`/`ldaxr`/`ldxp`/`ldaxp` .. `stxr`/`stlxr`/`stxp`/`stlxp`)
/// and RISC-V64 (`lr.w`/`lr.d` .. `sc.w`/`sc.d`) exclusive pairs sharing an unmodified 8-byte base
/// register inside `insts`, permitting up to two early-exit conditional branches and intra-op
/// predicated ALU ops (e.g. `ccmp`) between load and store with no intervening memory ops,
/// divisions, or `CALLOTHER`s.
///
/// Returns `(paired_load_mask, paired_store_mask)` indexed by instruction position in `insts`.
pub(crate) fn find_paired_a64_exclusives_decoded<T: AsRef<gndli_sleigh::DecodedInst>>(
    insts: &[T],
    isa: &IsaInfo,
) -> Option<(Vec<bool>, Vec<bool>)> {
    let n = insts.len();
    let mut loads = vec![false; n];
    let mut stores = vec![false; n];
    if !scan_paired_exclusives_decoded(insts, isa, |i, j, _, _, _, _| {
        loads[i] = true;
        stores[j] = true;
    }) {
        return None;
    }
    Some((loads, stores))
}

/// Collects every early-exit `CBranch` inside paired AArch64 `ld{a}x{r,p}..st{l}x{r,p}` sequences
/// in `insts` so `JitEngine` can arm `cpu.exclusive` bit-exact with Tier-0 when a taken early exit
/// bails out via `OptOp::BailIfNonZero`.
#[cfg(all(
    feature = "cit-runtime",
    not(target_family = "wasm"),
    any(target_arch = "x86_64", target_arch = "aarch64", feature = "cranelift")
))]
pub(crate) fn collect_paired_a64_early_exits_decoded<T: AsRef<gndli_sleigh::DecodedInst>>(
    insts: &[T],
    isa: &IsaInfo,
    out: &mut Vec<A64ExclEarlyExit>,
) {
    out.clear();
    if isa.arch != gndli_core::ArchId::Aarch64 {
        return;
    }
    let _scanned =
        scan_paired_exclusives_decoded(insts, isa, |i, _j, kind, rn, load_bytes, exits| {
            let ld_pc = insts[i].as_ref().addr.offset;
            let addr_delta = if kind == ExclKind::A64Pair {
                u64::from(load_bytes)
            } else {
                0
            };
            for &(cbranch_pc, _target_pc) in exits {
                out.push(A64ExclEarlyExit {
                    ld_pc,
                    cbranch_pc,
                    rn_offset: rn.offset,
                    addr_delta,
                    excl_size: u64::from(load_bytes),
                });
            }
        });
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

fn is_matching_a64_stxp(ops: &[PcodeInst], isa: &IsaInfo, rn: Varnode, elem_bytes: u32) -> bool {
    let mut pass_cnt = 0usize;
    let mut status_cnt = 0usize;
    let mut store_cnt = 0usize;
    let mut rn_aliases: [Varnode; 4] = [rn; 4];
    let mut alias_len = 1usize;
    let mut addr2_vn: Option<Varnode> = None;
    for op in ops {
        match op.op {
            PcodeOp::Copy => {
                if let (Some(out), Some(&inp)) = (op.output, op.inputs.first())
                    && out.space == isa.unique_space
                    && rn_aliases[..alias_len].contains(&inp)
                    && alias_len < rn_aliases.len()
                {
                    rn_aliases[alias_len] = out;
                    alias_len += 1;
                }
            }
            PcodeOp::IntAdd => {
                if let (Some(out), Some(&a), Some(&b)) =
                    (op.output, op.inputs.first(), op.inputs.get(1))
                    && out.space == isa.unique_space
                    && out.size == 8
                    && rn_aliases[..alias_len].contains(&a)
                    && is_const_space(isa, b)
                    && b.offset == u64::from(elem_bytes)
                {
                    addr2_vn = Some(out);
                }
            }
            PcodeOp::CallOther => {
                let uid = op.user_op.or_else(|| {
                    op.inputs
                        .first()
                        .map(|v| gndli_sleigh::UserOpId(v.offset as u32))
                });
                match uid.and_then(|u| isa.user_op_name(u)) {
                    Some("ExclusiveMonitorPass") => {
                        let Some(&arg) = op.inputs.get(1) else {
                            return false;
                        };
                        if !rn_aliases[..alias_len].contains(&arg) || op.output.is_none() {
                            return false;
                        }
                        pass_cnt += 1;
                    }
                    Some("ExclusiveMonitorsStatus") => {
                        if op.output.is_none() || store_cnt != 2 {
                            return false;
                        }
                        status_cnt += 1;
                    }
                    _ => return false,
                }
            }
            PcodeOp::Store => {
                let Some(&ptr) = op.inputs.get(1) else {
                    return false;
                };
                if op.target_space != Some(isa.default_space)
                    || op.inputs.get(2).is_none_or(|v| v.size != elem_bytes)
                    || pass_cnt != 1
                {
                    return false;
                }
                if store_cnt == 0 {
                    if !rn_aliases[..alias_len].contains(&ptr) {
                        return false;
                    }
                    store_cnt = 1;
                } else if store_cnt == 1 {
                    if Some(ptr) != addr2_vn {
                        return false;
                    }
                    store_cnt = 2;
                } else {
                    return false;
                }
            }
            PcodeOp::Load
            | PcodeOp::Call
            | PcodeOp::CallInd
            | PcodeOp::BranchInd
            | PcodeOp::Return => return false,
            _ => {}
        }
    }
    pass_cnt == 1 && status_cnt == 1 && store_cnt == 2
}

fn is_matching_rv_sc(ops: &[PcodeInst], isa: &IsaInfo, rn: Varnode, load_bytes: u32) -> bool {
    let mut rn_aliases: [Varnode; 4] = [rn; 4];
    let mut alias_len = 1usize;
    let mut store_cnt = 0usize;
    let mut cbranch_cnt = 0usize;
    for op in ops {
        match op.op {
            PcodeOp::Copy => {
                if let (Some(out), Some(&inp)) = (op.output, op.inputs.first())
                    && out.space == isa.unique_space
                    && rn_aliases[..alias_len].contains(&inp)
                    && alias_len < rn_aliases.len()
                {
                    rn_aliases[alias_len] = out;
                    alias_len += 1;
                }
            }
            PcodeOp::Store => {
                let Some(&ptr) = op.inputs.get(1) else {
                    return false;
                };
                if op.target_space != Some(isa.default_space)
                    || !rn_aliases[..alias_len].contains(&ptr)
                    || op.inputs.get(2).is_none_or(|v| v.size != load_bytes)
                {
                    return false;
                }
                store_cnt += 1;
            }
            PcodeOp::CBranch => {
                cbranch_cnt += 1;
            }
            PcodeOp::Load
            | PcodeOp::CallOther
            | PcodeOp::Branch
            | PcodeOp::Call
            | PcodeOp::CallInd
            | PcodeOp::BranchInd
            | PcodeOp::Return => return false,
            _ => {}
        }
    }
    store_cnt == 1 && cbranch_cnt <= 1
}

/// Replaces `ExclusiveMonitorPass` with `1`, `ExclusiveMonitorsStatus` with `0`, and eliminates
/// the single always-not-taken failure skip branch for a verified paired AArch64
/// `stxr`/`stlxr`/`stxp`/`stlxp` (leaving RISC-V `sc.{w,d}` P-Code intact so architectural
/// `RESERVE*` registers stay bit-exact).
pub(crate) fn rewrite_paired_a64_stxr(ops: &[PcodeInst], isa: &IsaInfo) -> Vec<PcodeInst> {
    if isa.arch != gndli_core::ArchId::Aarch64 {
        return ops.to_vec();
    }
    let mut check_vn: Option<Varnode> = None;
    let mut not_check_vn: Option<Varnode> = None;
    let mut branch_cnt = 0usize;
    for op in ops {
        if matches!(op.op, PcodeOp::Branch | PcodeOp::CBranch) {
            branch_cnt += 1;
        }
        if op.op == PcodeOp::CallOther
            && let Some(out) = op.output
        {
            let uid = op.user_op.or_else(|| {
                op.inputs
                    .first()
                    .map(|v| gndli_sleigh::UserOpId(v.offset as u32))
            });
            if uid.and_then(|u| isa.user_op_name(u)) == Some("ExclusiveMonitorPass") {
                check_vn = Some(out);
            }
        } else if op.op == PcodeOp::BoolNegate
            && let (Some(out), Some(&inp), Some(chk)) = (op.output, op.inputs.first(), check_vn)
            && inp == chk
        {
            not_check_vn = Some(out);
        } else if op.op == PcodeOp::IntEqual
            && let (Some(out), Some(&a), Some(&b), Some(chk)) =
                (op.output, op.inputs.first(), op.inputs.get(1), check_vn)
            && ((a == chk && is_const_space(isa, b) && b.offset == 0)
                || (b == chk && is_const_space(isa, a) && a.offset == 0))
        {
            not_check_vn = Some(out);
        }
    }
    let drop_dead_cbranch = branch_cnt == 1 && not_check_vn.is_some();
    let mut out_ops = Vec::with_capacity(ops.len());
    for op in ops {
        if drop_dead_cbranch
            && op.op == PcodeOp::CBranch
            && op.inputs.get(1).copied() == not_check_vn
        {
            continue;
        }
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
                    out_ops.push(PcodeInst {
                        op: PcodeOp::Copy,
                        output: Some(out),
                        inputs: vec![Varnode {
                            space: isa.const_space,
                            offset: v,
                            size: out.size,
                        }],
                        target_space: None,
                        user_op: None,
                    });
                    continue;
                }
            }
        }
        out_ops.push(op.clone());
    }
    out_ops
}

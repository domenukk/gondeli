//! General multi-ISA read-only jump-table recovery for [`crate::pipeline`].
//!
//! Recognizes range-guarded PC-relative, table-base-relative, scaled-offset (e.g. ARM/Thumb
//! `tbb`/`tbh`), and absolute jump tables in `gndli_ir::MidFunc`, validates every decoded
//! target address against `ProgramView` executable segments and function bounds, lifts newly
//! discovered target basic blocks using `gndli-lift`, and returns [`gndli_ir::ResolvedSwitch`]
//! descriptors so `gndli-ir` lowers each indirect jump directly into `Terminator::Switch`
//! prior to SSA construction.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use gndli_core::{AddrRange, Address, BlockId, Endianness, Perms, ProgramView, Varnode};
use gndli_ir::{
    BinaryOp, CastKind, EffectOp, ExprId, MidFunc, PureExpr, ResolvedSwitch, Terminator, ValueId,
    build_def_expr_map,
};
use gndli_lift::{
    BasicBlock, BlockKey, CfgEdge, CfgEdgeKind, LiftedFunction, Lifter, LruLiftCache,
    NullLiftCache, lift_function_with_stop, normalize_arm_interwork,
};
use gndli_sleigh::{CompiledIsa, ContextState, DecodedInst, Decoder, IsaInfo, SleighError};

/// Minimum number of entries to accept as a jump table.
const MIN_TABLE_ENTRIES: u64 = 2;

/// Maximum number of entries to decode from a single jump table.
const MAX_TABLE_ENTRIES: u64 = 256;

/// Maximum fallback distance from function entry when a function lacks an explicit `size`.
const MAX_FALLBACK_SPAN: u64 = 65_536;

struct IsaRefDecoder<'a>(&'a CompiledIsa);

impl Decoder for IsaRefDecoder<'_> {
    fn decode(
        &self,
        addr: Address,
        bytes: &[u8],
        ctx: ContextState,
    ) -> Result<DecodedInst, SleighError> {
        self.0.decode(addr, bytes, ctx)
    }

    fn spec_digest(&self) -> [u8; 32] {
        self.0.spec_digest()
    }

    fn isa_info(&self) -> &IsaInfo {
        self.0.info()
    }
}

/// Discovered jump-table pattern paired with its resolved target `(addr, context)` keys.
pub(crate) struct DiscoveredJumpTable {
    pub(crate) switch: ResolvedSwitch,
    pub(crate) targets: Vec<BlockKey>,
}

/// Scan `mid` for range-guarded RO jump tables backing `Terminator::Indirect` blocks.
///
/// When `all_fn_entries` is supplied (hoisted once per `ProgramView`), skips the per-function
/// `view.functions()` scan.
pub(crate) fn discover_jump_tables(
    mid: &MidFunc,
    lifted: &LiftedFunction,
    view: &ProgramView,
    isa: &CompiledIsa,
    all_fn_entries: Option<&BTreeSet<Address>>,
) -> Vec<DiscoveredJumpTable> {
    if !mid
        .blocks
        .values()
        .any(|b| matches!(b.term, Terminator::Indirect(_)))
    {
        return Vec::new();
    }
    let defs = build_def_expr_map(mid);
    let mut load_defs: BTreeMap<ValueId, (ExprId, u32)> = BTreeMap::new();
    for eff in &mid.effects {
        if let EffectOp::Load {
            dst, addr, size, ..
        } = *eff
        {
            load_defs.insert(dst, (addr, size));
        }
    }

    // Build predecessor map `succ -> [pred]`.
    let mut preds: BTreeMap<BlockId, Vec<BlockId>> = BTreeMap::new();
    for (&bid, blk) in &mid.blocks {
        for succ in blk.term.successors() {
            preds.entry(succ).or_default().push(bid);
        }
    }

    // Map `BlockId -> ContextState` from the lifted function so ARM/Thumb mode is preserved.
    let mut bid_ctx: BTreeMap<BlockId, ContextState> = BTreeMap::new();
    for (&(_, ctx), bb) in &lifted.blocks {
        bid_ctx.insert(bb.id, ctx);
    }

    // Reuse hoisted function entries when available to avoid per-function `O(F)` scans.
    let owned_entries: Option<BTreeSet<Address>> = if all_fn_entries.is_some() {
        None
    } else {
        Some(view.functions().map(|f| f.entry).collect())
    };
    let empty_entries = BTreeSet::new();
    let other_entries = all_fn_entries
        .or(owned_entries.as_ref())
        .unwrap_or(&empty_entries);
    let fn_size = view.function_at(lifted.entry).and_then(|f| f.size);
    let ram_space = view.default_space().map_or(mid.default_space, |s| s.id);
    let endian = view
        .space(ram_space)
        .map_or(view.endian(), |s| s.endianness());
    let ptr_bytes = (isa.info().addr_bits / 8).clamp(1, 8);
    let mut results = Vec::new();

    for (&ind_bid, ind_blk) in &mid.blocks {
        let Terminator::Indirect(target_expr) = ind_blk.term else {
            continue;
        };
        let Some(pat) = match_jump_target(mid, &defs, &load_defs, target_expr, ptr_bytes) else {
            continue;
        };
        let Some(guard) = find_range_guard(mid, &defs, &preds, ind_bid, pat.index_val) else {
            continue;
        };
        let guard_count = guard.count;
        let base_case = guard.base_case;
        let default_addr = guard.default_addr;
        let guard_sel = guard.guard_sel;
        if !(MIN_TABLE_ENTRIES..=MAX_TABLE_ENTRIES).contains(&guard_count) {
            continue;
        }
        // When the guard subtracts `base_case` from the un-biased selector `guard_sel == index_val`
        // (e.g. `var_2 - 1 < 12` with constant-folded `*(uint8_t *)(var_2 + 1727)`), advance
        // `table_base` by `base_case * entry_size` so entry 0 lands at `1728`.
        let eff_table_base = if guard_sel == pat.index_val && base_case > 0 {
            pat.table_base
                .wrapping_add(base_case.wrapping_mul(u64::from(pat.entry_size)))
        } else {
            pat.table_base
        };
        let (sel_reg, sel_bits, case_base) =
            if let Some((r, b)) = resolve_selector_reg(mid, guard_sel) {
                (r, b, base_case)
            } else if let Some(rv) = guard.raw_guard_sel
                && let Some((r, b)) = resolve_selector_reg(mid, rv)
                && !block_writes_varnode(mid, ind_blk, r)
                && guard.pred_bid.is_some_and(|pb| {
                    mid.blocks
                        .get(&pb)
                        .is_some_and(|blk| !block_writes_varnode_after(mid, blk, rv, r))
                })
            {
                (r, b, 0)
            } else {
                continue;
            };
        let table_addr = Address::new(ram_space, eff_table_base);
        let Some(seg) = view.segment_at(table_addr) else {
            continue;
        };
        // Require read-only initialized memory (allow executable segment for ARM/Thumb literal
        // pools emitted inline right after `tbb`/`tbh`).
        if !seg.perms.contains(Perms::READ) || seg.perms.contains(Perms::WRITE) {
            continue;
        }
        let total_bytes = (guard_count as usize).saturating_mul(pat.entry_size as usize);
        let Ok(raw) = view.read_bytes(table_addr, total_bytes) else {
            continue;
        };

        let ind_ctx = bid_ctx
            .get(&ind_bid)
            .copied()
            .unwrap_or(lifted.entry_context);
        let mut cases = BTreeMap::new();
        let mut targets = Vec::new();
        let mut valid = true;
        for idx in 0..guard_count {
            let start = (idx as usize) * (pat.entry_size as usize);
            let slice = &raw[start..start + (pat.entry_size as usize)];
            let entry_val = decode_entry(slice, endian, pat.signed);
            let scaled = entry_val.wrapping_shl(u32::from(pat.shift));
            let target_off = match pat.rel_base {
                Some(base) => (base as i128).wrapping_add(scaled) as u64,
                None => scaled as u64,
            };
            let raw_target = Address::new(ram_space, target_off);
            let (norm_target, target_ctx, _) =
                normalize_arm_interwork(isa.info(), raw_target, ind_ctx);
            if !is_valid_case_target(view, lifted.entry, fn_size, other_entries, norm_target) {
                valid = false;
                break;
            }
            let case_val = u128::from(case_base).wrapping_add(u128::from(idx));
            cases.insert(case_val, norm_target);
            // Preserve `target_ctx` computed from `raw_target` so ARM/Thumb interworking mode
            // switches (LSB=1) are not lost after normalizing `norm_target`.
            targets.push((norm_target, target_ctx));
        }
        if !valid || cases.is_empty() {
            continue;
        }
        let ind_block_addr = ind_blk.origin_range.start_addr();
        results.push(DiscoveredJumpTable {
            switch: ResolvedSwitch {
                ind_block_addr,
                selector_reg: sel_reg,
                selector_bits: sel_bits,
                cases,
                default: default_addr,
            },
            targets,
        });
    }
    results
}

/// Clone `lifted` and splice in any newly decoded basic blocks reachable from `tables`'s case
/// targets (splitting existing blocks cleanly if a target lands mid-block).
///
/// Shares `lift_cache` across switch targets (when provided) and passes `out.blocks` keys as a
/// stop-set to [`lift_function_with_stop`] so shared post-switch tails are never re-lifted.
pub(crate) fn augment_lifted_with_tables(
    lifted: &LiftedFunction,
    tables: &[DiscoveredJumpTable],
    view: &ProgramView,
    isa: &CompiledIsa,
    lift_cache: Option<&Arc<LruLiftCache>>,
) -> LiftedFunction {
    if let Some(cache) = lift_cache {
        augment_with_cache(lifted, tables, view, isa, Arc::clone(cache))
    } else {
        augment_with_cache(lifted, tables, view, isa, NullLiftCache::default())
    }
}

fn augment_with_cache<C: gndli_lift::LiftCache>(
    lifted: &LiftedFunction,
    tables: &[DiscoveredJumpTable],
    view: &ProgramView,
    isa: &CompiledIsa,
    cache: C,
) -> LiftedFunction {
    let mut out = lifted.clone();
    let mut lifter = Lifter::new(IsaRefDecoder(isa), cache);
    if !isa.call_fixups().is_empty() {
        lifter = lifter.with_call_fixups(isa.call_fixups().to_vec());
    }
    if !isa.call_other_fixups().is_empty() {
        lifter = lifter.with_call_other_fixups(isa.call_other_fixups().to_vec());
    }
    let mut next_bid = out.blocks.values().map(|b| b.id.0).max().unwrap_or(0) + 1;
    let mut stop_keys: BTreeSet<BlockKey> = out.blocks.keys().copied().collect();

    for tbl in tables {
        let mut uniq_targets: BTreeSet<BlockKey> = BTreeSet::new();
        for &tkey in &tbl.targets {
            uniq_targets.insert(tkey);
        }
        for tkey in uniq_targets {
            let (norm, ctx) = tkey;
            if out.blocks.contains_key(&tkey) {
                continue;
            }
            // If `norm` lies strictly inside an existing block, split that block at `norm`.
            if split_existing_block_at(&mut out, tkey, &mut next_bid) {
                stop_keys.insert(tkey);
                continue;
            }
            let Ok(sub) = lift_function_with_stop(&lifter, view, norm, Some(ctx), &stop_keys)
            else {
                continue;
            };
            for (skey, mut sbb) in sub.blocks {
                if out.blocks.contains_key(&skey) {
                    continue;
                }
                if split_existing_block_at(&mut out, skey, &mut next_bid) {
                    stop_keys.insert(skey);
                    continue;
                }
                // Truncate `sbb` if one of its trailing instructions overlaps an already-known
                // block entry in `out`.
                let mut cur_ctx = skey.1;
                let mut cut_at: Option<(usize, Address, ContextState)> = None;
                for (i, ins) in sbb.insts.iter().enumerate() {
                    if i > 0 {
                        let k = (ins.decoded.addr, cur_ctx);
                        if out.blocks.contains_key(&k) {
                            cut_at = Some((i, ins.decoded.addr, cur_ctx));
                            break;
                        }
                    }
                    cur_ctx = ins.decoded.next_context;
                }
                if let Some((cut, cut_addr, cut_ctx)) = cut_at {
                    sbb.insts.truncate(cut);
                    sbb.range = AddrRange {
                        space: sbb.range.space,
                        start: sbb.range.start,
                        end: cut_addr.offset,
                    };
                    sbb.edges = vec![CfgEdge {
                        kind: CfgEdgeKind::Fallthrough,
                        target: Some(cut_addr),
                        target_context: Some(cut_ctx),
                    }];
                }
                sbb.id = BlockId(next_bid);
                next_bid += 1;
                stop_keys.insert(skey);
                out.blocks.insert(skey, sbb);
            }
        }
    }
    out
}

fn split_existing_block_at(lifted: &mut LiftedFunction, key: BlockKey, next_bid: &mut u64) -> bool {
    let owner = lifted.blocks.iter().find_map(|(&bk, bb)| {
        if bk == key || bk.1 != key.1 {
            return None;
        }
        let pos = bb
            .insts
            .iter()
            .enumerate()
            .skip(1)
            .find_map(|(i, ins)| (ins.decoded.addr == key.0).then_some(i))?;
        Some((bk, pos))
    });
    let Some((owner_key, split_idx)) = owner else {
        return false;
    };
    let Some(mut head) = lifted.blocks.remove(&owner_key) else {
        return false;
    };
    let tail_insts = head.insts.split_off(split_idx);
    let tail_edges = core::mem::replace(
        &mut head.edges,
        vec![CfgEdge {
            kind: CfgEdgeKind::Fallthrough,
            target: Some(key.0),
            target_context: Some(key.1),
        }],
    );
    let old_end = head.range.end;
    head.range = AddrRange {
        space: head.range.space,
        start: head.range.start,
        end: key.0.offset,
    };
    let tail_id = BlockId(*next_bid);
    *next_bid += 1;
    let tail = BasicBlock {
        id: tail_id,
        range: AddrRange {
            space: head.range.space,
            start: key.0.offset,
            end: old_end,
        },
        insts: tail_insts,
        edges: tail_edges,
    };
    lifted.blocks.insert(owner_key, head);
    lifted.blocks.insert(key, tail);
    true
}

struct JumpTablePattern {
    table_base: u64,
    rel_base: Option<u64>,
    entry_size: u32,
    signed: bool,
    shift: u8,
    index_val: ValueId,
}

fn peel_assign(mid: &MidFunc, defs: &BTreeMap<ValueId, ExprId>, mut e: ExprId) -> ExprId {
    for _ in 0..8 {
        match mid.exprs.get(e.index()) {
            Some(PureExpr::Value(v)) if defs.contains_key(v) => e = defs[v],
            _ => break,
        }
    }
    e
}

fn const_u64(mid: &MidFunc, defs: &BTreeMap<ValueId, ExprId>, mut e: ExprId) -> Option<u64> {
    for _ in 0..8 {
        match mid.exprs.get(e.index())? {
            PureExpr::Const { value, .. } => return u64::try_from(*value).ok(), // HYGIENE: reject >64-bit offsets
            PureExpr::GlobalAddr { addr, .. } => return Some(addr.offset),
            PureExpr::Value(v) => e = *defs.get(v)?,
            PureExpr::Cast {
                kind:
                    CastKind::ZExt
                    | CastKind::SExt
                    | CastKind::Bitcast
                    | CastKind::PtrToInt
                    | CastKind::IntToPtr,
                src,
                ..
            } => e = *src,
            _ => return None,
        }
    }
    None
}

fn match_jump_target(
    mid: &MidFunc,
    defs: &BTreeMap<ValueId, ExprId>,
    load_defs: &BTreeMap<ValueId, (ExprId, u32)>,
    target: ExprId,
    ptr_bytes: u32,
) -> Option<JumpTablePattern> {
    let mut t = peel_assign(mid, defs, target);
    // Strip trailing instruction-alignment masks emitted by indirect jumps (e.g. RISC-V
    // `jalr`/`c.jr` `& !1` = `0xfffffffffffffffe` or ARM `bx` `& !1`).
    if let Some(PureExpr::Binary {
        op: BinaryOp::BitAnd,
        bits,
        lhs,
        rhs,
    }) = mid.exprs.get(t.index())
    {
        let align_mask = gndli_ir::bit_mask(*bits) & !1u128;
        if let Some(PureExpr::Const { value, .. }) = mid.exprs.get(rhs.index())
            && (*value & gndli_ir::bit_mask(*bits)) == align_mask
        {
            t = peel_assign(mid, defs, *lhs);
        } else if let Some(PureExpr::Const { value, .. }) = mid.exprs.get(lhs.index())
            && (*value & gndli_ir::bit_mask(*bits)) == align_mask
        {
            t = peel_assign(mid, defs, *rhs);
        }
    }
    // Pattern 1: `base_const + offset_expr` (or commuted).
    if let Some(PureExpr::Binary {
        op: BinaryOp::Add,
        lhs,
        rhs,
        ..
    }) = mid.exprs.get(t.index())
    {
        for (a, b) in [(*lhs, *rhs), (*rhs, *lhs)] {
            if let Some(rel_base) = const_u64(mid, defs, a)
                && let Some((addr_expr, size, signed, shift)) =
                    match_loaded_offset(mid, defs, load_defs, b)
                && matches!(size, 1 | 2 | 4 | 8)
                && let Some((table_base, index_val)) = match_table_addr(mid, defs, addr_expr, size)
            {
                return Some(JumpTablePattern {
                    table_base,
                    rel_base: Some(rel_base),
                    entry_size: size,
                    signed,
                    shift,
                    index_val,
                });
            }
        }
    }
    // Pattern 2: absolute pointer load `*(void **)(table_base + idx * ptr_bytes)`.
    if let Some((addr_expr, size, _, 0)) = match_loaded_offset(mid, defs, load_defs, t)
        && size == ptr_bytes
        && let Some((table_base, index_val)) = match_table_addr(mid, defs, addr_expr, size)
    {
        return Some(JumpTablePattern {
            table_base,
            rel_base: None,
            entry_size: size,
            signed: false,
            shift: 0,
            index_val,
        });
    }
    None
}

fn match_loaded_offset(
    mid: &MidFunc,
    defs: &BTreeMap<ValueId, ExprId>,
    load_defs: &BTreeMap<ValueId, (ExprId, u32)>,
    mut e: ExprId,
) -> Option<(ExprId, u32, bool, u8)> {
    let mut signed = false;
    let mut shift = 0u8;
    for _ in 0..8 {
        match mid.exprs.get(e.index())? {
            PureExpr::Cast {
                kind: CastKind::SExt,
                src,
                ..
            } => {
                signed = true;
                e = *src;
            }
            PureExpr::Cast {
                kind: CastKind::ZExt | CastKind::Bitcast | CastKind::Trunc | CastKind::PtrToInt,
                src,
                ..
            } => e = *src,
            PureExpr::Binary {
                op: BinaryOp::Shl,
                lhs,
                rhs,
                ..
            } if shift == 0 => {
                if let Some(k) = const_u64(mid, defs, *rhs)
                    && k <= 3
                {
                    shift = k as u8;
                    e = *lhs;
                    continue;
                }
                return None;
            }
            PureExpr::Value(v) => {
                if let Some(&(addr, size)) = load_defs.get(v) {
                    return Some((addr, size, signed, shift));
                }
                e = *defs.get(v)?;
            }
            _ => return None,
        }
    }
    None
}

fn match_table_addr(
    mid: &MidFunc,
    defs: &BTreeMap<ValueId, ExprId>,
    addr: ExprId,
    entry_size: u32,
) -> Option<(u64, ValueId)> {
    let a = peel_assign(mid, defs, addr);
    match mid.exprs.get(a.index())? {
        PureExpr::PtrAdd {
            base,
            index,
            stride,
            ..
        } if *stride > 0 && (*stride as u32) == entry_size => {
            let tb = const_u64(mid, defs, *base)?;
            let idx = peel_to_index_val(mid, defs, *index, 1)?;
            Some((tb, idx))
        }
        PureExpr::Binary {
            op: BinaryOp::Add,
            lhs,
            rhs,
            ..
        } => {
            for (b, s) in [(*lhs, *rhs), (*rhs, *lhs)] {
                if let Some(tb) = const_u64(mid, defs, b)
                    && let Some(idx) = peel_to_index_val(mid, defs, s, entry_size)
                {
                    return Some((tb, idx));
                }
            }
            None
        }
        _ => None,
    }
}

fn peel_to_index_val(
    mid: &MidFunc,
    defs: &BTreeMap<ValueId, ExprId>,
    expr: ExprId,
    need_stride: u32,
) -> Option<ValueId> {
    let mut e = expr;
    let mut stride_left = need_stride;
    for _ in 0..8 {
        match mid.exprs.get(e.index())? {
            PureExpr::Binary {
                op: BinaryOp::Shl,
                lhs,
                rhs,
                ..
            } if stride_left > 1 => {
                let k = const_u64(mid, defs, *rhs)?;
                if k < 8 && (1u32 << k) == stride_left {
                    stride_left = 1;
                    e = *lhs;
                    continue;
                }
                return None;
            }
            PureExpr::Binary {
                op: BinaryOp::Mul,
                lhs,
                rhs,
                ..
            } if stride_left > 1 => {
                let k = const_u64(mid, defs, *rhs)?;
                if k == u64::from(stride_left) {
                    stride_left = 1;
                    e = *lhs;
                    continue;
                }
                return None;
            }
            // RV64 zero-extend-and-shift idiom: `(x << 32) >> 30` == `(uint32_t)x << 2`.
            PureExpr::Binary {
                op: BinaryOp::LShr,
                lhs,
                rhs,
                ..
            } if stride_left > 1 => {
                let rsh = const_u64(mid, defs, *rhs)?;
                let inner = peel_assign(mid, defs, *lhs);
                if let Some(PureExpr::Binary {
                    op: BinaryOp::Shl,
                    lhs: ilhs,
                    rhs: irhs,
                    ..
                }) = mid.exprs.get(inner.index())
                    && let Some(lsh) = const_u64(mid, defs, *irhs)
                    && lsh > rsh
                    && (lsh - rsh) < 8
                    && (1u32 << (lsh - rsh)) == stride_left
                {
                    stride_left = 1;
                    e = *ilhs;
                    continue;
                }
                return None;
            }
            PureExpr::Cast {
                kind: CastKind::ZExt | CastKind::SExt | CastKind::Trunc | CastKind::Bitcast,
                src,
                ..
            } => e = *src,
            PureExpr::Extract {
                low_bit: 0, src, ..
            } => e = *src,
            PureExpr::Value(v) => {
                if stride_left == 1 && mid.values.get(v.index()).and_then(|i| i.source).is_some() {
                    return Some(*v);
                }
                if let Some(&def) = defs.get(v) {
                    e = def;
                } else if stride_left == 1 {
                    return Some(*v);
                } else {
                    return None;
                }
            }
            _ => return None,
        }
    }
    None
}

struct RangeGuard {
    count: u64,
    base_case: u64,
    default_addr: Address,
    guard_sel: ValueId,
    raw_guard_sel: Option<ValueId>,
    pred_bid: Option<BlockId>,
}

fn find_range_guard(
    mid: &MidFunc,
    defs: &BTreeMap<ValueId, ExprId>,
    preds: &BTreeMap<BlockId, Vec<BlockId>>,
    ind_bid: BlockId,
    index_val: ValueId,
) -> Option<RangeGuard> {
    let idx_src = mid.values.get(index_val.index()).and_then(|i| i.source);
    let pred_list = preds.get(&ind_bid)?;
    for &pbid in pred_list {
        let pblk = mid.blocks.get(&pbid)?;
        let Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } = pblk.term
        else {
            continue;
        };
        let (is_then, default_bb) = if then_bb == ind_bid {
            (true, else_bb)
        } else if else_bb == ind_bid {
            (false, then_bb)
        } else {
            continue;
        };
        let default_addr = mid.blocks.get(&default_bb)?.origin_range.start_addr();
        if let Some(ub) = extract_upper_bound(mid, defs, cond, is_then, index_val, idx_src) {
            return Some(RangeGuard {
                count: ub.count,
                base_case: ub.base_case,
                default_addr,
                guard_sel: ub.sel_val,
                raw_guard_sel: ub.raw_sel,
                pred_bid: Some(pbid),
            });
        }
    }
    None
}

struct UpperBound {
    count: u64,
    base_case: u64,
    sel_val: ValueId,
    raw_sel: Option<ValueId>,
}

fn extract_upper_bound(
    mid: &MidFunc,
    defs: &BTreeMap<ValueId, ExprId>,
    mut cond: ExprId,
    mut want_true: bool,
    index_val: ValueId,
    idx_src: Option<Varnode>,
) -> Option<UpperBound> {
    for _ in 0..8 {
        match mid.exprs.get(cond.index())? {
            PureExpr::Unary {
                op: gndli_ir::UnaryOp::BoolNot,
                arg,
                ..
            } => {
                want_true = !want_true;
                cond = *arg;
            }
            PureExpr::Value(v) => cond = *defs.get(v)?,
            PureExpr::Binary {
                op: BinaryOp::Eq,
                lhs,
                rhs,
                ..
            } if const_u64(mid, defs, *rhs) == Some(0) => {
                want_true = !want_true;
                cond = *lhs;
            }
            PureExpr::Binary {
                op: BinaryOp::Ne,
                lhs,
                rhs,
                ..
            } if const_u64(mid, defs, *rhs) == Some(0) => {
                cond = *lhs;
            }
            PureExpr::Binary { op, lhs, rhs, .. } => {
                let eff_op = if want_true { *op } else { op.invert_cmp()? };
                let (sel_expr, bound, norm_op) = if let Some(c) = const_u64(mid, defs, *rhs) {
                    (*lhs, c, eff_op)
                } else {
                    let c = const_u64(mid, defs, *lhs)?;
                    (*rhs, c, eff_op.swap_cmp()?)
                };
                let count = match norm_op {
                    BinaryOp::ULt => bound,
                    BinaryOp::ULe => bound.checked_add(1)?,
                    _ => return None,
                };
                let raw_sel = match mid.exprs.get(sel_expr.index()) {
                    Some(PureExpr::Value(v)) => Some(*v),
                    _ => None,
                };
                let (sel_v, base_case) =
                    match_guard_selector(mid, defs, sel_expr, index_val, idx_src)?;
                return Some(UpperBound {
                    count,
                    base_case,
                    sel_val: sel_v,
                    raw_sel,
                });
            }
            _ => return None,
        }
    }
    None
}

fn match_guard_selector(
    mid: &MidFunc,
    defs: &BTreeMap<ValueId, ExprId>,
    mut e: ExprId,
    index_val: ValueId,
    idx_src: Option<Varnode>,
) -> Option<(ValueId, u64)> {
    let mut base_case = 0u64;
    let mut only_add_bias = true;
    for _ in 0..8 {
        match mid.exprs.get(e.index())? {
            PureExpr::Cast {
                kind: CastKind::ZExt | CastKind::SExt | CastKind::Trunc | CastKind::Bitcast,
                src,
                ..
            } => e = *src,
            PureExpr::Extract {
                low_bit: 0, src, ..
            } => e = *src,
            PureExpr::Binary {
                op: BinaryOp::Sub,
                lhs,
                rhs,
                ..
            } => {
                if let Some(c) = const_u64(mid, defs, *rhs) {
                    base_case = base_case.wrapping_add(c);
                    only_add_bias = false;
                    e = *lhs;
                    continue;
                }
                break;
            }
            PureExpr::Binary {
                op: BinaryOp::Add,
                bits: ab,
                lhs,
                rhs,
            } => {
                let mask = gndli_ir::bit_mask((*ab).clamp(8, 64));
                let neg_delta = const_u64(mid, defs, *rhs)
                    .map(|c| (c, *lhs))
                    .or_else(|| const_u64(mid, defs, *lhs).map(|c| (c, *rhs)))
                    .and_then(|(c, inner)| {
                        let d = (u128::from(c) ^ mask).wrapping_add(1) & mask;
                        (d > 0 && d <= 4096).then_some((d as u64, inner))
                    });
                if let Some((d, inner)) = neg_delta {
                    base_case = base_case.wrapping_add(d);
                    e = inner;
                    continue;
                }
                break;
            }
            PureExpr::Value(v) => {
                if *v == index_val {
                    return Some((*v, base_case));
                }
                let v_src = mid.values.get(v.index()).and_then(|i| i.source);
                if idx_src.is_some() && v_src == idx_src {
                    // The bias subtraction overwrote the same architectural register that holds
                    // `index_val` at the indirect jump (e.g. `sub eax, 1; cmp eax, 9; jmp [tab+rax*4]`),
                    // so reading that register at the jump reads the already-unbiased 0..count index.
                    return Some((index_val, 0));
                }
                if let Some(&def) = defs.get(v) {
                    e = def;
                } else {
                    break;
                }
            }
            _ => break,
        }
    }
    // Accept when the guard directly checks an equivalent un-biased expression whose value is
    // `index_val`'s definition (e.g. `if (x % 10 < 9)` where `x % 10` was recomputed inline).
    if base_case == 0 || only_add_bias {
        return Some((index_val, 0));
    }
    None
}

fn varnodes_overlap(a: Varnode, b: Varnode) -> bool {
    a.space == b.space
        && a.offset < b.offset.saturating_add(u64::from(b.size))
        && b.offset < a.offset.saturating_add(u64::from(a.size))
}

fn block_writes_varnode(mid: &MidFunc, blk: &gndli_ir::MidBlock, reg: Varnode) -> bool {
    if blk.phis.iter().any(|p| {
        mid.values
            .get(p.dst.index())
            .and_then(|i| i.source)
            .is_some_and(|s| varnodes_overlap(s, reg))
    }) {
        return true;
    }
    blk.effects.iter().any(|&eid| {
        let mut hit = false;
        let eff = &mid.effects[eid.index()];
        if matches!(eff, EffectOp::Call { .. }) {
            return true;
        }
        eff.for_each_def(|v| {
            if mid
                .values
                .get(v.index())
                .and_then(|i| i.source)
                .is_some_and(|s| varnodes_overlap(s, reg))
            {
                hit = true;
            }
        });
        hit
    })
}

fn block_writes_varnode_after(
    mid: &MidFunc,
    blk: &gndli_ir::MidBlock,
    after_val: ValueId,
    reg: Varnode,
) -> bool {
    let mut seen = blk.phis.iter().any(|p| p.dst == after_val);
    for &eid in &blk.effects {
        let eff = &mid.effects[eid.index()];
        if seen {
            if matches!(eff, EffectOp::Call { .. }) {
                return true;
            }
            let mut hit = false;
            eff.for_each_def(|v| {
                if mid
                    .values
                    .get(v.index())
                    .and_then(|i| i.source)
                    .is_some_and(|s| varnodes_overlap(s, reg))
                {
                    hit = true;
                }
            });
            if hit {
                return true;
            }
        } else {
            eff.for_each_def(|v| {
                if v == after_val {
                    seen = true;
                }
            });
        }
    }
    !seen
}

fn resolve_selector_reg(mid: &MidFunc, sel: ValueId) -> Option<(Varnode, u16)> {
    let info = mid.values.get(sel.index())?;
    let vn = info.source?;
    Some((vn, info.bits.clamp(8, 64)))
}

fn decode_entry(bytes: &[u8], endian: Endianness, signed: bool) -> i128 {
    match bytes.len() {
        1 => {
            if signed {
                i128::from(bytes[0] as i8)
            } else {
                i128::from(bytes[0])
            }
        }
        2 => {
            let v = endian.read_u16([bytes[0], bytes[1]]);
            if signed {
                i128::from(v as i16)
            } else {
                i128::from(v)
            }
        }
        4 => {
            let v = endian.read_u32([bytes[0], bytes[1], bytes[2], bytes[3]]);
            if signed {
                i128::from(v as i32)
            } else {
                i128::from(v)
            }
        }
        8 => {
            let v = endian.read_u64([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]);
            if signed {
                i128::from(v as i64)
            } else {
                i128::from(v)
            }
        }
        _ => 0,
    }
}

fn is_valid_case_target(
    view: &ProgramView,
    entry: Address,
    fn_size: Option<u64>,
    other_entries: &BTreeSet<Address>,
    target: Address,
) -> bool {
    if target == entry || other_entries.contains(&target) {
        return false;
    }
    let Some(seg) = view.segment_at(target) else {
        return false;
    };
    if !seg.perms.contains(Perms::EXECUTE) {
        return false;
    }
    if let Some(sz) = fn_size
        && sz > 0
    {
        return target.offset >= entry.offset && target.offset < entry.offset.saturating_add(sz);
    }
    target.offset.abs_diff(entry.offset) <= MAX_FALLBACK_SPAN
}

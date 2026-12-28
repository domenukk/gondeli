//! Affine stack-pointer tracking, escape detection, and stack-slot promotion (LLIL -> MLIL).
//!
//! Tracks SSA values equal to `entry_sp + const_offset` (including saved frame pointers such as
//! `fp = sp + const`), detects escaping or dynamically indexed stack addresses (recording
//! [`LoadGuard`]s and marking affected slots `escaped = true`), and promotes non-escaping
//! constant-offset stack loads/stores into typed [`SlotId`] SSA values.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{Address, ArchId, BlockId, ProgramView, TypeDef, TypeId, TypeStore};
use gndli_sleigh::CompiledIsa;

use crate::dom::DomTree;
use crate::error::IrError;
use crate::ir::{
    BinaryOp, CallTarget, CastKind, EffectId, EffectOp, ExprId, InferredType, IrDiagnosticKind,
    LoadGuard, MidFunc, PureExpr, SlotId, SlotInfo, Terminator, TypeLock, ValueId, ValueOrigin,
    sext_u128,
};
use crate::ssa;

/// Abstract affine stack-offset lattice for an SSA value or expression.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StackVal {
    /// Not yet evaluated (bottom).
    Unvisited,
    /// Known exact byte offset `entry_sp + offset`.
    Offset(i64),
    /// Dynamically indexed stack address anchored at a known local base `entry_sp + base`.
    DynamicFrom(i64),
    /// Unknown or dynamically indexed stack-derived address.
    DynamicStack,
    /// Known scalar constant `c` (used to fold `sp + const_val`).
    Const(i128),
    /// Non-stack value (or unknown).
    Other,
}

/// Summary statistics returned by [`promote_stack_slots`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StackPromoStats {
    /// Total stack slots discovered.
    pub slots_discovered: usize,
    /// Slots marked as escaping (kept in memory).
    pub slots_escaped: usize,
    /// Non-escaping load/store effects rewritten to `LoadSlot`/`StoreSlot` and promoted to SSA.
    pub accesses_promoted: usize,
    /// Number of [`LoadGuard`]s recorded.
    pub guards_added: usize,
}

/// Parsed DWARF `DW_TAG_variable` `DW_OP_fbreg` local variable record attached to a function.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DwarfLocalInfo {
    /// Signed byte offset relative to function entry stack pointer.
    pub sp_offset: i64,
    /// Backing `ProgramDb` type identifier.
    pub type_id: TypeId,
    /// Byte size of the local variable (when known from `TypeStore`).
    pub size: u64,
    /// Original source identifier name.
    pub name: String,
}

/// Parse all `dwarf.local.*` annotations attached to `entry_addr` in deterministic order.
#[must_use]
pub fn parse_dwarf_locals(view: &ProgramView, entry_addr: Address) -> Vec<DwarfLocalInfo> {
    let mut out = Vec::new();
    let types = view.types();
    for ann in view.annotations_at(entry_addr) {
        if !ann.key.starts_with("dwarf.local.") {
            continue;
        }
        let mut parts = ann.text.splitn(3, ':');
        let (Some(off_s), Some(tid_s), Some(name)) = (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        let (Ok(sp_offset), Ok(tid_raw)) = (off_s.parse::<i64>(), tid_s.parse::<u64>()) else {
            continue;
        };
        if name.is_empty() {
            continue;
        }
        let type_id = TypeId(tid_raw);
        let size = match types.size_of(type_id) {
            Ok(Some(sz)) => sz,
            Ok(None) => 0,
            Err(_err) => 0,
        };
        out.push(DwarfLocalInfo {
            sp_offset,
            type_id,
            size,
            name: name.to_string(),
        });
    }
    out.sort_by(|a, b| {
        a.sp_offset
            .cmp(&b.sp_offset)
            .then_with(|| a.name.cmp(&b.name))
    });
    out
}

/// Track affine stack offsets, detect escaping stack addresses, create [`SlotInfo`] records,
/// rewrite non-escaping constant-offset stack loads/stores, and promote whole-slot accesses to SSA.
pub fn promote_stack_slots(func: &mut MidFunc) -> Result<StackPromoStats, IrError> {
    promote_stack_slots_with_view(func, None)
}

/// Variant of [`promote_stack_slots`] that uses optional `ProgramView` metadata (callee ABI
/// prototypes, RO format strings, and DWARF `DW_OP_fbreg` local variable intervals) to tighten
/// outgoing stack-argument windows and escape bounds without sacrificing soundness.
pub fn promote_stack_slots_with_view(
    func: &mut MidFunc,
    view: Option<&ProgramView>,
) -> Result<StackPromoStats, IrError> {
    promote_stack_slots_with_isa(func, view, None)
}

/// Variant of [`promote_stack_slots_with_view`] that also accepts an optional [`CompiledIsa`]
/// to resolve PLT stub callee names (`printf`, `memcpy`, etc.) when sizing outgoing stack windows.
pub fn promote_stack_slots_with_isa(
    func: &mut MidFunc,
    view: Option<&ProgramView>,
    isa: Option<&CompiledIsa>,
) -> Result<StackPromoStats, IrError> {
    let Some(sp_vn) = func.sp_reg else {
        return Ok(StackPromoStats::default());
    };
    let dwarf_locals = view
        .map(|v| parse_dwarf_locals(v, func.entry_addr))
        .unwrap_or_default();
    let dom = DomTree::compute(func);
    let sp_offsets = compute_affine_offsets(func, &dom, sp_vn);

    // 1. Collect all constant-offset stack accesses and escape sites.
    #[derive(Clone, Copy)]
    struct Access {
        eid: EffectId,
        offset: i64,
        size: u32,
        is_store: bool,
    }
    let mut accesses: Vec<Access> = Vec::new();
    let mut escaped_offsets: BTreeSet<i64> = BTreeSet::new();
    let mut dynamic_bases: BTreeSet<i64> = BTreeSet::new();
    let mut any_dynamic_escape = false;
    let mut new_guards: Vec<LoadGuard> = Vec::new();

    for &bb in &dom.rpo {
        let block = &func.blocks[&bb];
        for &eid in &block.effects {
            let eff = &func.effects[eid.index()];
            match eff {
                EffectOp::Load {
                    space,
                    addr,
                    size,
                    volatile,
                    ..
                } if *space == func.default_space && !volatile => {
                    match eval_expr_stack(func, &sp_offsets, *addr) {
                        StackVal::Offset(off) => {
                            accesses.push(Access {
                                eid,
                                offset: off,
                                size: *size,
                                is_store: false,
                            });
                        }
                        StackVal::DynamicFrom(base_off) => {
                            let _ins = dynamic_bases.insert(base_off);
                            new_guards.push(LoadGuard {
                                effect: eid,
                                space: *space,
                                min_offset: Some(base_off),
                                max_offset: None,
                                reason: format!("dynamically indexed stack load (sp{base_off:+})"),
                            });
                        }
                        StackVal::DynamicStack => {
                            any_dynamic_escape = true;
                            new_guards.push(LoadGuard {
                                effect: eid,
                                space: *space,
                                min_offset: None,
                                max_offset: None,
                                reason: "dynamically indexed stack load".to_string(),
                            });
                        }
                        _ => {}
                    }
                }
                EffectOp::Store {
                    space,
                    addr,
                    val,
                    size,
                    volatile,
                    ..
                } => {
                    // Check if stored value itself is a stack pointer -> escape!
                    check_escape_expr(
                        func,
                        &sp_offsets,
                        *val,
                        eid,
                        "stack address stored to memory",
                        &mut escaped_offsets,
                        &mut dynamic_bases,
                        &mut any_dynamic_escape,
                        &mut new_guards,
                    );
                    if *space == func.default_space && !volatile {
                        match eval_expr_stack(func, &sp_offsets, *addr) {
                            StackVal::Offset(off) => {
                                accesses.push(Access {
                                    eid,
                                    offset: off,
                                    size: *size,
                                    is_store: true,
                                });
                            }
                            StackVal::DynamicFrom(base_off) => {
                                let _ins = dynamic_bases.insert(base_off);
                                new_guards.push(LoadGuard {
                                    effect: eid,
                                    space: *space,
                                    min_offset: Some(base_off),
                                    max_offset: None,
                                    reason: format!(
                                        "dynamically indexed stack store (sp{base_off:+})"
                                    ),
                                });
                            }
                            StackVal::DynamicStack => {
                                any_dynamic_escape = true;
                                new_guards.push(LoadGuard {
                                    effect: eid,
                                    space: *space,
                                    min_offset: None,
                                    max_offset: None,
                                    reason: "dynamically indexed stack store".to_string(),
                                });
                            }
                            _ => {}
                        }
                    }
                }
                EffectOp::Call { target, args, .. } => {
                    if let CallTarget::Indirect(e) = target {
                        check_escape_expr(
                            func,
                            &sp_offsets,
                            *e,
                            eid,
                            "stack address used as indirect call target",
                            &mut escaped_offsets,
                            &mut dynamic_bases,
                            &mut any_dynamic_escape,
                            &mut new_guards,
                        );
                    }
                    for &a in args {
                        check_escape_expr(
                            func,
                            &sp_offsets,
                            a,
                            eid,
                            "stack address passed to call",
                            &mut escaped_offsets,
                            &mut dynamic_bases,
                            &mut any_dynamic_escape,
                            &mut new_guards,
                        );
                    }
                }
                EffectOp::CallOther { args, .. } => {
                    for &a in args {
                        check_escape_expr(
                            func,
                            &sp_offsets,
                            a,
                            eid,
                            "stack address passed to CallOther",
                            &mut escaped_offsets,
                            &mut dynamic_bases,
                            &mut any_dynamic_escape,
                            &mut new_guards,
                        );
                    }
                }
                _ => {}
            }
        }
        match &block.term {
            Terminator::Indirect(e) => {
                if let Some(&last_eid) = block.effects.last() {
                    check_escape_expr(
                        func,
                        &sp_offsets,
                        *e,
                        last_eid,
                        "stack address used in indirect branch",
                        &mut escaped_offsets,
                        &mut dynamic_bases,
                        &mut any_dynamic_escape,
                        &mut new_guards,
                    );
                } else if matches!(
                    eval_expr_stack(func, &sp_offsets, *e),
                    StackVal::Offset(_) | StackVal::DynamicFrom(_) | StackVal::DynamicStack
                ) {
                    any_dynamic_escape = true;
                }
            }
            Terminator::Return(vals) => {
                for &v in vals {
                    match eval_expr_stack(func, &sp_offsets, v) {
                        StackVal::Offset(off) => {
                            let _ins = escaped_offsets.insert(off);
                        }
                        StackVal::DynamicFrom(_) | StackVal::DynamicStack => {
                            any_dynamic_escape = true;
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    if accesses.is_empty() && new_guards.is_empty() {
        return Ok(StackPromoStats::default());
    }

    // 2. Group exact `(offset, size)` accesses into candidate slots and detect partial overlaps.
    let mut intervals: BTreeMap<i64, u32> = BTreeMap::new();
    let mut has_overlap_offsets: BTreeSet<i64> = BTreeSet::new();
    for acc in &accesses {
        if acc.size == 0 || acc.size > 16 {
            let _ins = has_overlap_offsets.insert(acc.offset);
            continue;
        }
        if let Some(&prev_size) = intervals.get(&acc.offset) {
            if prev_size != acc.size {
                intervals.insert(acc.offset, prev_size.max(acc.size));
                let _ins = has_overlap_offsets.insert(acc.offset);
            }
        } else {
            intervals.insert(acc.offset, acc.size);
        }
    }
    let sorted: Vec<(i64, u32)> = intervals.iter().map(|(&o, &s)| (o, s)).collect();
    // Sweep-line overlap detection catching nested multi-interval overlaps (e.g. [-16,0), [-12,-8), [-8,-4)).
    let mut active: Vec<(i64, i64)> = Vec::new();
    let mut max_end = i64::MIN;
    for &(o, s) in &sorted {
        let end = o.saturating_add(i64::from(s));
        active.retain(|&(_, prev_end)| prev_end > o);
        if o < max_end {
            let _ins = has_overlap_offsets.insert(o);
            for &(prev_o, _) in &active {
                let _ins_p = has_overlap_offsets.insert(prev_o);
            }
        }
        active.push((o, end));
        if end > max_end {
            max_end = end;
        }
    }

    // 3. Convert escaped offsets & dynamic bases into bounded intervals whenever covered by a
    //    DWARF local variable; fall back conservatively to unbounded escape otherwise.
    let mut escaped_ranges: Vec<(i64, i64)> = Vec::new();
    let mut unbounded_escapes: Vec<i64> = Vec::new();
    for &e in &escaped_offsets {
        if let Some((lo, hi)) = enclosing_dwarf_range(&dwarf_locals, e) {
            escaped_ranges.push((lo, hi));
        } else {
            unbounded_escapes.push(e);
            // When entry SP (`0`) itself escapes on a downward-growing stack (e.g. RISC-V/ARM
            // `-O0` `va_start` storing `sp_entry` and later subtracting `-56` to walk the
            // register-save area), protect the top 64-byte register-save window `[-64, 0)`.
            if !func.stack_growth_positive && e >= 0 {
                // Protect the variadic register-save window below entry SP (64 B GPRs, or
                // 192 B = 64 B GPR + 128 B SIMD/FP on AAPCS64).
                let save_bytes: i64 =
                    if view.is_some_and(|v| v.arch() == gndli_core::ArchId::Aarch64) {
                        192
                    } else {
                        64
                    };
                escaped_ranges.push((-save_bytes, 0));
            }
        }
    }
    for &b in &dynamic_bases {
        if let Some((lo, hi)) = enclosing_dwarf_range(&dwarf_locals, b) {
            escaped_ranges.push((lo, hi));
        } else {
            any_dynamic_escape = true;
        }
    }

    // Allocate SlotInfo entries and determine which slots are safe to promote.
    let mut offset_to_slot: BTreeMap<i64, SlotId> = BTreeMap::new();
    let mut promotable: BTreeSet<SlotId> = BTreeSet::new();
    let mut stats = StackPromoStats::default();

    for (offset, size) in sorted {
        let is_local_frame = if func.stack_growth_positive {
            offset >= 0
        } else {
            offset < 0
        };
        let end = offset.saturating_add(i64::from(size));
        let in_escaped_range = escaped_ranges
            .iter()
            .any(|&(lo, hi)| end > lo && offset < hi);
        let in_unbounded = unbounded_escapes
            .iter()
            .any(|&e| end > e && (is_local_frame || e >= offset));
        let addr_escaped = any_dynamic_escape || in_escaped_range || in_unbounded;
        let escaped = addr_escaped || has_overlap_offsets.contains(&offset);

        let dwarf_hit = dwarf_locals
            .iter()
            .find(|d| d.sp_offset == offset && d.size == u64::from(size));
        let (slot_ty, name_hint) = if let (Some(dl), Some(v)) = (dwarf_hit, view) {
            let it = crate::types::inferred_from_type_id(dl.type_id, v.types());
            let is_scalar = !matches!(it, InferredType::Void | InferredType::Unknown(_))
                && !is_aggregate_tid(v.types(), dl.type_id);
            (
                if is_scalar {
                    it
                } else {
                    InferredType::Unknown(size.saturating_mul(8))
                },
                dl.name.clone(),
            )
        } else {
            let fallback = if offset < 0 {
                format!("var_{:x}", offset.unsigned_abs())
            } else {
                format!("arg_stack_{offset:x}")
            };
            (InferredType::Unknown(size.saturating_mul(8)), fallback)
        };

        let slot_id = SlotId(func.slots.len() as u32);
        func.slots.push(SlotInfo {
            id: slot_id,
            stack_offset: offset,
            size,
            escaped,
            ty: slot_ty,
            type_lock: TypeLock::Soft,
            name_hint: Some(name_hint),
            high_var: None,
        });
        offset_to_slot.insert(offset, slot_id);
        stats.slots_discovered += 1;
        if escaped {
            stats.slots_escaped += 1;
        } else if is_local_frame {
            // Also require that the slot is not the raw callee-call return-address push slot
            // right before a Call (we only promote if it has a matching Load and is never
            // overwritten with a constant return address? Actually even promoting saved regs
            // is sound as long as the slot isn't read by the callee — and wait: on x86_64 a
            // `CALL` pushes the return address at `[rsp-8]`, which the callee reads via `RET`!
            // That's why we exclude any slot whose offset equals `sp_at_call`!).
            let _ins = promotable.insert(slot_id);
        }
    }

    // Record escape diagnostics and LoadGuards.
    for guard in new_guards {
        func.push_diag(
            IrDiagnosticKind::StackEscape,
            func.origin_addrs
                .get(guard.effect.index())
                .copied()
                .flatten(),
            guard.reason.clone(),
        );
        func.load_guards.push(guard);
        stats.guards_added += 1;
    }

    // Exclude any slot at/below the active SP at a Call site OR inside the outgoing stack-arg
    // window (`[call_sp, call_sp + ret_slot + window)` on downward stacks), computed per callee
    // from its known ABI prototype/format string (defaulting to 64 bytes when unknown/variadic).
    let self_has_stack_args = accesses.iter().any(|a| {
        if func.stack_growth_positive {
            a.offset < 0
        } else {
            a.offset >= func.extrapop.max(0)
        }
    });
    let mut block_exit_sp: BTreeMap<BlockId, StackVal> = BTreeMap::new();
    let assign_defs = crate::opt::build_def_expr_map(func);
    let mut plt_cache: BTreeMap<Address, Option<String>> = BTreeMap::new();
    const DEFAULT_OUTGOING_ARG_WINDOW: i64 = 64;
    let ret_slot = if func.stack_growth_positive {
        0
    } else {
        func.extrapop.max(0)
    };
    for &bb in &dom.rpo {
        let mut active_sp = if bb == func.entry {
            StackVal::Offset(0)
        } else if let Some(phi_sp) = func.blocks[&bb]
            .phis
            .iter()
            .find(|p| func.values[p.dst.index()].source == Some(sp_vn))
        {
            sp_offsets
                .get(phi_sp.dst.index())
                .copied()
                .filter(|&v| v != StackVal::Unvisited)
                .unwrap_or(StackVal::DynamicStack)
        } else if let Some(&idom) = dom.idom.get(&bb)
            && idom != bb
            && let Some(&prev) = block_exit_sp.get(&idom)
        {
            prev
        } else {
            StackVal::DynamicStack
        };

        for &eid in &func.blocks[&bb].effects {
            match &func.effects[eid.index()] {
                EffectOp::Assign { dst, .. } if func.values[dst.index()].source == Some(sp_vn) => {
                    active_sp = sp_offsets
                        .get(dst.index())
                        .copied()
                        .filter(|&v| v != StackVal::Unvisited)
                        .unwrap_or(StackVal::DynamicStack);
                }
                EffectOp::Call { target, args, .. } => {
                    let arg_win = if matches!(target, CallTarget::Direct(a) if *a == func.entry_addr)
                        && !self_has_stack_args
                        && !any_dynamic_escape
                    {
                        0
                    } else {
                        call_outgoing_arg_window(
                            func,
                            view,
                            isa,
                            &assign_defs,
                            &mut plt_cache,
                            target,
                            args,
                            DEFAULT_OUTGOING_ARG_WINDOW,
                        )
                    };
                    let window = ret_slot.saturating_add(arg_win);
                    match active_sp {
                        StackVal::Offset(call_sp) => {
                            let to_drop: Vec<SlotId> = promotable
                                .iter()
                                .copied()
                                .filter(|&sid| {
                                    let so = func.slots[sid.index()].stack_offset;
                                    let se =
                                        so.saturating_add(i64::from(func.slots[sid.index()].size));
                                    if func.stack_growth_positive {
                                        se > call_sp.saturating_sub(window)
                                    } else {
                                        so < call_sp.saturating_add(window)
                                    }
                                })
                                .collect();
                            for sid in to_drop {
                                let _rem = promotable.remove(&sid);
                            }
                        }
                        StackVal::DynamicFrom(_)
                        | StackVal::DynamicStack
                        | StackVal::Unvisited
                        | StackVal::Other
                        | StackVal::Const(_) => {
                            promotable.clear();
                        }
                    }
                }
                EffectOp::CallOther { .. } => {
                    // Architectural userops (e.g. ARM `setISAMode`, x86 `endbr64`, SIMD shuffles)
                    // do not create an outgoing callee stack frame; pointer args are already
                    // checked for escape in `check_escape_expr` above.
                }
                _ => {}
            }
        }
        block_exit_sp.insert(bb, active_sp);
    }

    // 4. Rewrite Load/Store of non-escaping slots into LoadSlot/StoreSlot.
    //    Re-thread MemorySSA afterwards because removed Stores no longer define their out_mem!
    let mut rewrote_any = false;
    for acc in accesses {
        let Some(&slot) = offset_to_slot.get(&acc.offset) else {
            continue;
        };
        if !promotable.contains(&slot) || acc.size != func.slots[slot.index()].size {
            continue;
        }
        if acc.is_store {
            if let EffectOp::Store { val, size, .. } = func.effects[acc.eid.index()] {
                func.effects[acc.eid.index()] = EffectOp::StoreSlot {
                    slot,
                    offset: 0,
                    size,
                    val,
                };
                rewrote_any = true;
            }
        } else if let EffectOp::Load { dst, size, .. } = func.effects[acc.eid.index()] {
            func.effects[acc.eid.index()] = EffectOp::LoadSlot {
                dst,
                slot,
                offset: 0,
                size,
            };
            rewrote_any = true;
        }
    }

    if rewrote_any {
        ssa::rebuild_memory_ssa(func)?;
        stats.accesses_promoted = ssa::promote_slots(func, &promotable)?;
    }

    Ok(stats)
}

#[allow(clippy::too_many_arguments)] // HYGIENE: internal helper accumulating escape findings in place
fn check_escape_expr(
    func: &MidFunc,
    sp_offsets: &[StackVal],
    expr: ExprId,
    eid: EffectId,
    reason: &str,
    escaped_offsets: &mut BTreeSet<i64>,
    dynamic_bases: &mut BTreeSet<i64>,
    any_dynamic: &mut bool,
    guards: &mut Vec<LoadGuard>,
) {
    match eval_expr_stack(func, sp_offsets, expr) {
        StackVal::Offset(off) => {
            if escaped_offsets.insert(off) {
                guards.push(LoadGuard {
                    effect: eid,
                    space: func.default_space,
                    min_offset: Some(off),
                    max_offset: Some(off),
                    reason: format!("{reason} (sp{off:+})"),
                });
            }
        }
        StackVal::DynamicFrom(base_off) => {
            if dynamic_bases.insert(base_off) {
                guards.push(LoadGuard {
                    effect: eid,
                    space: func.default_space,
                    min_offset: Some(base_off),
                    max_offset: None,
                    reason: format!("{reason} (sp{base_off:+}, dynamic)"),
                });
            }
        }
        StackVal::DynamicStack if !*any_dynamic => {
            *any_dynamic = true;
            guards.push(LoadGuard {
                effect: eid,
                space: func.default_space,
                min_offset: None,
                max_offset: None,
                reason: format!("{reason} (dynamic)"),
            });
        }
        _ => {}
    }
}

fn compute_affine_offsets(
    func: &MidFunc,
    dom: &DomTree,
    sp_vn: gndli_core::Varnode,
) -> Vec<StackVal> {
    let mut map: Vec<StackVal> = vec![StackVal::Unvisited; func.values.len()];
    for (idx, info) in func.values.iter().enumerate() {
        if info.source == Some(sp_vn)
            && matches!(info.origin, ValueOrigin::LiveIn(_) | ValueOrigin::Param(_))
        {
            map[idx] = StackVal::Offset(0);
        }
    }

    let mut expr_cache: Vec<StackVal> = vec![StackVal::Unvisited; func.exprs.len()];
    let mut read_in_iter: Vec<u8> = vec![0; func.values.len()];
    let mut work: Vec<(ExprId, bool)> = Vec::new();
    // Track single-block saved/restored FP/SP stack spills (e.g. `push rbp; mov rbp, rsp`).
    for _iter in 0..8 {
        let mut changed = false;
        expr_cache.fill(StackVal::Unvisited);
        read_in_iter.fill(0);
        for &bb in &dom.rpo {
            let block = &func.blocks[&bb];
            for phi in &block.phis {
                let mut acc = StackVal::Unvisited;
                for &(_, in_v) in &phi.incoming {
                    let v = map
                        .get(in_v.index())
                        .copied()
                        .unwrap_or(StackVal::Unvisited);
                    acc = meet_stack_val(acc, v);
                }
                if acc != StackVal::Unvisited && map[phi.dst.index()] != acc {
                    map[phi.dst.index()] = acc;
                    if read_in_iter[phi.dst.index()] != 0 {
                        expr_cache.fill(StackVal::Unvisited);
                        read_in_iter.fill(0);
                    }
                    changed = true;
                }
            }
            for &eid in &block.effects {
                if let EffectOp::Assign { dst, expr } = func.effects[eid.index()] {
                    let val = eval_expr_stack_cached(
                        func,
                        &map,
                        expr,
                        &mut expr_cache,
                        &mut read_in_iter,
                        &mut work,
                    );
                    if val != StackVal::Unvisited && map[dst.index()] != val {
                        map[dst.index()] = val;
                        if read_in_iter[dst.index()] != 0 {
                            expr_cache.fill(StackVal::Unvisited);
                            read_in_iter.fill(0);
                        }
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    map
}

fn eval_expr_stack(func: &MidFunc, map: &[StackVal], root: ExprId) -> StackVal {
    // Fast path for trivial leaf expressions without allocating a map.
    match func.exprs[root.index()] {
        PureExpr::Const { bits, value } => {
            return if bits <= 128 {
                StackVal::Const(sext_u128(value, bits))
            } else {
                StackVal::Other
            };
        }
        PureExpr::Value(vid) => {
            return match map.get(vid.index()).copied().unwrap_or(StackVal::Unvisited) {
                StackVal::Unvisited => StackVal::Other,
                other => other,
            };
        }
        PureExpr::AddrOf { slot, .. } => {
            return StackVal::Offset(func.slots[slot.index()].stack_offset);
        }
        _ => {}
    }
    let mut stack: Vec<(ExprId, bool)> = vec![(root, false)];
    let mut vals: gndli_core::FastMap<ExprId, StackVal> = gndli_core::new_fast_map();
    while let Some((id, ready)) = stack.pop() {
        if vals.contains_key(&id) {
            continue;
        }
        if !ready {
            stack.push((id, true));
            let base = stack.len();
            func.exprs[id.index()].for_each_child(|c| {
                if !vals.contains_key(&c) {
                    stack.push((c, false));
                }
            });
            stack[base..].reverse();
            continue;
        }
        let v = eval_stack_node(func, map, id, |c| vals[&c]);
        vals.insert(id, v);
    }
    vals[&root]
}

fn eval_expr_stack_cached(
    func: &MidFunc,
    map: &[StackVal],
    root: ExprId,
    cache: &mut [StackVal],
    read_in_iter: &mut [u8],
    work: &mut Vec<(ExprId, bool)>,
) -> StackVal {
    let cached = cache[root.index()];
    if cached != StackVal::Unvisited {
        return cached;
    }
    work.clear();
    work.push((root, false));
    while let Some((id, ready)) = work.pop() {
        if cache[id.index()] != StackVal::Unvisited {
            continue;
        }
        if !ready {
            work.push((id, true));
            let base = work.len();
            func.exprs[id.index()].for_each_child(|c| {
                if cache[c.index()] == StackVal::Unvisited {
                    work.push((c, false));
                }
            });
            work[base..].reverse();
            continue;
        }
        if let PureExpr::Value(vid) = func.exprs[id.index()]
            && let Some(slot) = read_in_iter.get_mut(vid.index())
        {
            *slot = 1;
        }
        let v = eval_stack_node(func, map, id, |c| cache[c.index()]);
        cache[id.index()] = v;
    }
    cache[root.index()]
}

fn eval_stack_node(
    func: &MidFunc,
    map: &[StackVal],
    id: ExprId,
    child_val: impl Fn(ExprId) -> StackVal,
) -> StackVal {
    match &func.exprs[id.index()] {
        PureExpr::Const { bits, value } => {
            if *bits <= 128 {
                StackVal::Const(sext_u128(*value, *bits))
            } else {
                StackVal::Other
            }
        }
        PureExpr::Value(vid) => {
            match map.get(vid.index()).copied().unwrap_or(StackVal::Unvisited) {
                StackVal::Unvisited => StackVal::Other,
                other => other,
            }
        }
        PureExpr::Cast {
            kind:
                CastKind::ZExt
                | CastKind::SExt
                | CastKind::Bitcast
                | CastKind::PtrToInt
                | CastKind::IntToPtr,
            bits,
            src,
        } => {
            let sv = child_val(*src);
            if *bits == func.addr_bits {
                sv
            } else if let StackVal::Const(c) = sv {
                StackVal::Const(c)
            } else {
                StackVal::Other
            }
        }
        PureExpr::Binary { op, lhs, rhs, .. } => {
            let lv = child_val(*lhs);
            let rv = child_val(*rhs);
            match (op, lv, rv) {
                (BinaryOp::Add, StackVal::Offset(o), StackVal::Const(c))
                | (BinaryOp::Add, StackVal::Const(c), StackVal::Offset(o)) => {
                    i64::try_from(i128::from(o) + c)
                        .map_or(StackVal::DynamicStack, StackVal::Offset)
                }
                (BinaryOp::Sub, StackVal::Offset(o), StackVal::Const(c)) => {
                    i64::try_from(i128::from(o) - c)
                        .map_or(StackVal::DynamicStack, StackVal::Offset)
                }
                (BinaryOp::Add, StackVal::Const(a), StackVal::Const(b)) => {
                    StackVal::Const(a.wrapping_add(b))
                }
                (BinaryOp::Sub, StackVal::Const(a), StackVal::Const(b)) => {
                    StackVal::Const(a.wrapping_sub(b))
                }
                (BinaryOp::Sub, StackVal::Offset(a), StackVal::Offset(b)) => {
                    StackVal::Const(i128::from(a) - i128::from(b))
                }
                (BinaryOp::Add, StackVal::Offset(o), _)
                | (BinaryOp::Add, _, StackVal::Offset(o)) => StackVal::DynamicFrom(o),
                (BinaryOp::Add | BinaryOp::Sub, StackVal::DynamicFrom(o), StackVal::Const(_))
                | (BinaryOp::Add, StackVal::Const(_), StackVal::DynamicFrom(o)) => {
                    StackVal::DynamicFrom(o)
                }
                (
                    BinaryOp::Add | BinaryOp::Sub,
                    StackVal::DynamicFrom(_) | StackVal::DynamicStack,
                    _,
                )
                | (BinaryOp::Add, _, StackVal::DynamicFrom(_) | StackVal::DynamicStack)
                | (BinaryOp::Sub, StackVal::Offset(_), _) => StackVal::DynamicStack,
                _ => StackVal::Other,
            }
        }
        PureExpr::PtrSub { base, offset, .. } => match child_val(*base) {
            StackVal::Offset(o) => o
                .checked_add(*offset)
                .map_or(StackVal::DynamicStack, StackVal::Offset),
            StackVal::DynamicFrom(o) => StackVal::DynamicFrom(o),
            StackVal::DynamicStack => StackVal::DynamicStack,
            _ => StackVal::Other,
        },
        PureExpr::PtrAdd { base, .. } => match child_val(*base) {
            StackVal::Offset(o) | StackVal::DynamicFrom(o) => StackVal::DynamicFrom(o),
            StackVal::DynamicStack => StackVal::DynamicStack,
            _ => StackVal::Other,
        },
        PureExpr::AddrOf { slot, .. } => StackVal::Offset(func.slots[slot.index()].stack_offset),
        _ => StackVal::Other,
    }
}

fn meet_stack_val(a: StackVal, b: StackVal) -> StackVal {
    if a == b {
        return a;
    }
    match (a, b) {
        (StackVal::Unvisited, x) | (x, StackVal::Unvisited) => x,
        (StackVal::Offset(_) | StackVal::DynamicFrom(_) | StackVal::DynamicStack, _)
        | (_, StackVal::Offset(_) | StackVal::DynamicFrom(_) | StackVal::DynamicStack) => {
            StackVal::DynamicStack
        }
        _ => StackVal::Other,
    }
}

fn enclosing_dwarf_range(locals: &[DwarfLocalInfo], off: i64) -> Option<(i64, i64)> {
    let mut best: Option<(i64, i64)> = None;
    for d in locals {
        if d.size == 0 || d.size > 1_048_576 {
            continue;
        }
        let lo = d.sp_offset;
        let hi = lo.saturating_add(d.size as i64);
        if off >= lo && off < hi {
            match best {
                None => best = Some((lo, hi)),
                Some((blo, bhi)) if (hi - lo) > (bhi - blo) => best = Some((lo, hi)),
                _ => {}
            }
        }
    }
    best
}

fn is_aggregate_tid(types: &TypeStore, tid: TypeId) -> bool {
    let r = match types.resolve_typedefs(tid) {
        Ok(v) => v,
        Err(_err) => tid,
    };
    matches!(
        types.get(r),
        Some(
            TypeDef::Struct { .. }
                | TypeDef::Union { .. }
                | TypeDef::Array { .. }
                | TypeDef::Opaque { .. }
        )
    )
}

#[allow(clippy::too_many_arguments)] // HYGIENE: internal helper sizing ABI outgoing arg window
fn call_outgoing_arg_window(
    func: &MidFunc,
    view: Option<&ProgramView>,
    isa: Option<&CompiledIsa>,
    defs: &BTreeMap<ValueId, ExprId>,
    plt_cache: &mut BTreeMap<Address, Option<String>>,
    target: &CallTarget,
    args: &[ExprId],
    default_win: i64,
) -> i64 {
    let (Some(v), CallTarget::Direct(addr)) = (view, target) else {
        return default_win;
    };
    let (max_int, max_flt, ptr_bytes): (usize, usize, i64) = match v.arch() {
        ArchId::X86_64 => (6, 8, 8),
        ArchId::Aarch64 | ArchId::Riscv64 => (8, 8, 8),
        ArchId::Riscv32 => (8, 8, 4),
        ArchId::Arm | ArchId::Thumb => (4, 0, 4),
        _ => return default_win,
    };
    let types = v.types();
    if let Some(frec) = v.function_at(*addr)
        && let Some(sig_id) = frec.signature
    {
        let rsig = match types.resolve_typedefs(sig_id) {
            Ok(r) => r,
            Err(_err) => sig_id,
        };
        if let Some(TypeDef::FuncProto {
            params, variadic, ..
        }) = types.get(rsig)
            && !variadic
            && params.iter().all(|p| !is_aggregate_tid(types, p.ty))
        {
            let mut int_n = 0usize;
            let mut flt_n = 0usize;
            for p in params {
                let pr = match types.resolve_typedefs(p.ty) {
                    Ok(r) => r,
                    Err(_err) => p.ty,
                };
                if matches!(types.get(pr), Some(TypeDef::Float { .. })) {
                    flt_n += 1;
                } else {
                    let sz = match types.size_of(pr) {
                        Ok(Some(s)) => s,
                        Ok(None) => ptr_bytes as u64,
                        Err(_err) => ptr_bytes as u64,
                    };
                    if ptr_bytes == 4 && sz > 4 {
                        int_n = ((int_n + 1) & !1) + 2;
                    } else {
                        int_n += 1;
                    }
                }
            }
            if flt_n <= max_flt {
                if int_n <= max_int {
                    return 0;
                }
                return ((int_n - max_int) as i64)
                    .saturating_mul(ptr_bytes)
                    .saturating_add(8);
            }
        }
    }
    let mut cand_names: Vec<String> = Vec::new();
    if let Some(f) = v.function_at(*addr)
        && !f.name.is_empty()
        && !f.name.starts_with("sub_")
    {
        cand_names.push(f.name.clone());
    }
    for s in v.symbols_at(*addr) {
        if !s.name.is_empty() && !s.name.starts_with('$') {
            cand_names.push(s.name.clone());
        }
    }
    if let Some(ci) = isa
        && let Some(plt_name) = plt_cache
            .entry(*addr)
            .or_insert_with(|| crate::plt::resolve_plt_symbol_name(v, ci, *addr))
            .clone()
    {
        cand_names.push(plt_name);
    }
    for raw in &cand_names {
        let base = raw.split('@').next().unwrap_or(raw.as_str());
        if let Some(arity) = known_libc_int_arity(base) {
            return if arity <= max_int { 0 } else { default_win };
        }
        if let Some(fmt_idx) = fmt_arg_index(base)
            && let Some(&fmt_expr) = args.get(fmt_idx)
            && let Some((int_specs, flt_specs)) =
                crate::plt::count_ro_fmt_args(func, v, defs, fmt_expr, ptr_bytes == 4)
            && fmt_idx + 1 + int_specs <= max_int
            && flt_specs <= max_flt
        {
            return 0;
        }
    }
    default_win
}

fn known_libc_int_arity(name: &str) -> Option<usize> {
    Some(match name {
        "rand" => 0,
        "malloc" | "free" | "strlen" | "strdup" | "puts" | "putchar" | "fflush" | "fclose"
        | "ftell" | "perror" | "atoi" | "atol" | "atoll" | "exit" | "_exit" | "_Exit" | "abort"
        | "getenv" | "system" | "srand" | "abs" | "labs" | "close" | "__stack_chk_fail" => 1,
        "calloc" | "realloc" | "strcmp" | "strcpy" | "strcat" | "strchr" | "strrchr" | "strstr"
        | "fputs" | "fputc" | "fopen" | "__aeabi_uidiv" | "__aeabi_idiv" | "__aeabi_uidivmod"
        | "__aeabi_idivmod" | "__udivsi3" | "__divsi3" | "__umodsi3" | "__modsi3" => 2,
        "memcpy" | "memmove" | "memset" | "memcmp" | "strnlen" | "strncmp" | "strncpy"
        | "strncat" | "fseek" | "strtol" | "strtoul" | "strtoll" | "strtoull" | "read"
        | "write" | "open" | "__aeabi_memcpy" | "__aeabi_memcpy4" | "__aeabi_memcpy8"
        | "__aeabi_memmove" | "__aeabi_memset" | "__aeabi_memclr" | "__aeabi_memclr4"
        | "__aeabi_memclr8" => 3,
        "fread" | "fwrite" | "qsort" | "__memcpy_chk" | "__memmove_chk" | "__memset_chk"
        | "__strcpy_chk" | "__strncpy_chk" | "__aeabi_uldivmod" | "__aeabi_ldivmod"
        | "__udivdi3" | "__divdi3" | "__umoddi3" | "__moddi3" => 4,
        "bsearch" => 5,
        _ => return None,
    })
}

fn fmt_arg_index(name: &str) -> Option<usize> {
    match name {
        "printf" => Some(0),
        "fprintf" | "sprintf" | "__printf_chk" => Some(1),
        "snprintf" | "__fprintf_chk" | "__sprintf_chk" => Some(2),
        "__snprintf_chk" => Some(3),
        _ => None,
    }
}

/// Helper checking whether a block belongs to a stack-aligned frame (`entry_sp` offset map).
#[must_use]
pub fn block_stack_offsets(func: &MidFunc) -> BTreeMap<BlockId, i64> {
    let Some(sp_vn) = func.sp_reg else {
        return BTreeMap::new();
    };
    let dom = DomTree::compute(func);
    let offsets = compute_affine_offsets(func, &dom, sp_vn);
    let mut out = BTreeMap::new();
    for &bb in &dom.rpo {
        let mut last = None;
        for &eid in &func.blocks[&bb].effects {
            if let EffectOp::Assign { dst, .. } = func.effects[eid.index()]
                && func.values[dst.index()].source == Some(sp_vn)
                && let Some(&StackVal::Offset(o)) = offsets.get(dst.index())
            {
                last = Some(o);
            }
        }
        if let Some(o) = last {
            out.insert(bb, o);
        }
    }
    out
}

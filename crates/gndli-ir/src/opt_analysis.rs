//! Known-bits abstract domain, dominator-scoped pure CSE, and dead-code elimination.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{BlockId, FastMap, FastSet, new_fast_map, new_fast_set};

use crate::dom::DomTree;
use crate::ir::{
    BinaryOp, CastKind, EffectId, EffectOp, ExprId, MidFunc, PureExpr, UnaryOp, ValueId, bit_mask,
};

/// Known-bits abstract domain (`zeros` bit `i = 1` means bit `i` is definitely `0`; `ones` bit
/// `i = 1` means bit `i` is definitely `1`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KnownBits {
    /// Bit-width (`1..=128`).
    pub bits: u16,
    /// Mask of bits proven to be `0`.
    pub zeros: u128,
    /// Mask of bits proven to be `1`.
    pub ones: u128,
}

impl KnownBits {
    /// Unknown value of width `bits`.
    #[must_use]
    pub const fn unknown(bits: u16) -> Self {
        Self {
            bits,
            zeros: 0,
            ones: 0,
        }
    }

    /// Exact constant value `val` of width `bits`.
    #[must_use]
    pub const fn constant(bits: u16, val: u128) -> Self {
        let m = bit_mask(bits);
        let v = val & m;
        Self {
            bits,
            zeros: (!v) & m,
            ones: v,
        }
    }

    /// Bitmask of bits that *may* be `1` (nonzero mask).
    #[must_use]
    pub const fn nonzero_mask(self) -> u128 {
        bit_mask(self.bits) & !self.zeros
    }

    /// Return the exact constant if every bit is known and consistent.
    #[must_use]
    pub const fn as_const(self) -> Option<u128> {
        let m = bit_mask(self.bits);
        if self.bits == 0 || self.bits > 128 {
            return None;
        }
        if ((self.zeros | self.ones) & m) == m && (self.zeros & self.ones) == 0 {
            Some(self.ones & m)
        } else {
            None
        }
    }

    /// Join (over-approximate) two [`KnownBits`] states at a CFG merge.
    #[must_use]
    pub const fn join(self, other: Self) -> Self {
        Self {
            bits: self.bits,
            zeros: self.zeros & other.zeros,
            ones: self.ones & other.ones,
        }
    }
}

/// Compute known-bits information for all SSA values in `func` (single iterative pass).
#[must_use]
pub fn compute_known_bits(func: &MidFunc) -> BTreeMap<ValueId, KnownBits> {
    let dom = DomTree::compute(func);
    let dense = compute_known_bits_with_dom(func, &dom);
    let mut out = BTreeMap::new();
    for (idx, kb_opt) in dense.into_iter().enumerate() {
        if let Some(kb) = kb_opt {
            out.insert(ValueId(idx as u32), kb);
        }
    }
    out
}

/// Dense known-bits pass reusing a caller-supplied [`DomTree`] and memoizing `ExprId` evaluations.
pub(crate) fn compute_known_bits_with_dom(func: &MidFunc, dom: &DomTree) -> Vec<Option<KnownBits>> {
    let mut vals: Vec<Option<KnownBits>> = vec![None; func.values.len()];
    let mut expr_cache: Vec<Option<KnownBits>> = vec![None; func.exprs.len()];
    for &bb in &dom.rpo {
        let block = &func.blocks[&bb];
        for phi in &block.phis {
            let bits = func.values[phi.dst.index()].bits;
            if bits > 128 {
                continue;
            }
            let mut acc: Option<KnownBits> = None;
            let mut all_known = true;
            for &(_, iv) in &phi.incoming {
                if let Some(kb) = vals.get(iv.index()).copied().flatten() {
                    acc = Some(match acc {
                        None => kb,
                        Some(prev) => prev.join(kb),
                    });
                } else {
                    all_known = false;
                    break;
                }
            }
            if all_known && let Some(kb) = acc {
                vals[phi.dst.index()] = Some(kb);
            }
        }
        for &eid in &block.effects {
            if let EffectOp::Assign { dst, expr } = func.effects[eid.index()] {
                let bits = func.values[dst.index()].bits;
                if bits <= 128 {
                    let kb = eval_known_bits_cached(func, expr, &vals, &mut expr_cache, 0);
                    vals[dst.index()] = Some(kb);
                }
            }
        }
    }
    vals
}

fn eval_known_bits_cached(
    func: &MidFunc,
    id: ExprId,
    vals: &[Option<KnownBits>],
    cache: &mut [Option<KnownBits>],
    depth: usize,
) -> KnownBits {
    if let Some(cached) = cache.get(id.index()).copied().flatten() {
        return cached;
    }
    let Some(bits) = func.expr_bits(id) else {
        return KnownBits::unknown(1);
    };
    if bits == 0 || bits > 128 || depth > 256 {
        return KnownBits::unknown(bits.min(128));
    }
    let m = bit_mask(bits);
    let res = match func.exprs[id.index()] {
        PureExpr::Const { value, .. } => KnownBits::constant(bits, value),
        PureExpr::Value(v) => vals
            .get(v.index())
            .copied()
            .flatten()
            .unwrap_or_else(|| KnownBits::unknown(bits)),
        PureExpr::Unary {
            op: UnaryOp::BitNot,
            arg,
            ..
        } => {
            let a = eval_known_bits_cached(func, arg, vals, cache, depth + 1);
            KnownBits {
                bits,
                zeros: a.ones & m,
                ones: a.zeros & m,
            }
        }
        PureExpr::Binary { op, lhs, rhs, .. } => {
            let a = eval_known_bits_cached(func, lhs, vals, cache, depth + 1);
            let b = eval_known_bits_cached(func, rhs, vals, cache, depth + 1);
            match op {
                BinaryOp::BitAnd => KnownBits {
                    bits,
                    zeros: (a.zeros | b.zeros) & m,
                    ones: (a.ones & b.ones) & m,
                },
                BinaryOp::BitOr => KnownBits {
                    bits,
                    zeros: (a.zeros & b.zeros) & m,
                    ones: (a.ones | b.ones) & m,
                },
                BinaryOp::BitXor => KnownBits {
                    bits,
                    zeros: ((a.zeros & b.zeros) | (a.ones & b.ones)) & m,
                    ones: ((a.zeros & b.ones) | (a.ones & b.zeros)) & m,
                },
                BinaryOp::Shl => {
                    if let Some(sh) = b.as_const() {
                        if sh >= u128::from(bits) {
                            KnownBits::constant(bits, 0)
                        } else {
                            let s = sh as u32;
                            KnownBits {
                                bits,
                                zeros: ((a.zeros << s) | bit_mask(s as u16)) & m,
                                ones: (a.ones << s) & m,
                            }
                        }
                    } else {
                        KnownBits::unknown(bits)
                    }
                }
                BinaryOp::LShr => {
                    if let Some(sh) = b.as_const() {
                        if sh >= u128::from(bits) {
                            KnownBits::constant(bits, 0)
                        } else {
                            let s = sh as u32;
                            let hi_zeros = m ^ bit_mask(bits - s as u16);
                            KnownBits {
                                bits,
                                zeros: ((a.zeros >> s) | hi_zeros) & m,
                                ones: (a.ones >> s) & m,
                            }
                        }
                    } else {
                        KnownBits::unknown(bits)
                    }
                }
                _ => KnownBits::unknown(bits),
            }
        }
        PureExpr::Cast {
            kind: crate::ir::CastKind::ZExt,
            src,
            ..
        } => {
            let sb = func.expr_bits(src).unwrap_or(bits);
            if sb < bits {
                let a = eval_known_bits_cached(func, src, vals, cache, depth + 1);
                let hi_zeros = m ^ bit_mask(sb);
                KnownBits {
                    bits,
                    zeros: (a.zeros | hi_zeros) & m,
                    ones: a.ones & bit_mask(sb),
                }
            } else {
                KnownBits::unknown(bits)
            }
        }
        _ => KnownBits::unknown(bits),
    };
    if let Some(slot) = cache.get_mut(id.index()) {
        *slot = Some(res);
    }
    res
}

pub(crate) fn run_dom_cse_with_dom(func: &mut MidFunc, dom: &DomTree) -> usize {
    if dom.rpo.is_empty() {
        return 0;
    }
    let mut intern_map: BTreeMap<PureExpr, u32> = BTreeMap::new();
    let mut canon_id: FastMap<ExprId, u32> = new_fast_map();
    let mut table: FastMap<u32, ValueId> = new_fast_map();
    let mut work: Vec<(ExprId, bool)> = Vec::new();
    let mut hits = 0usize;

    enum Frame {
        Enter(BlockId),
        Exit(Vec<u32>),
    }
    let mut stack = vec![Frame::Enter(func.entry)];
    while let Some(frame) = stack.pop() {
        match frame {
            Frame::Exit(keys) => {
                for k in keys {
                    let _rem = table.remove(&k);
                }
            }
            Frame::Enter(bb) => {
                let mut inserted = Vec::new();
                let eff_len = func.blocks[&bb].effects.len();
                for i in 0..eff_len {
                    let eid = func.blocks[&bb].effects[i];
                    if let EffectOp::Assign { dst, expr } = func.effects[eid.index()] {
                        if matches!(
                            func.exprs[expr.index()],
                            PureExpr::Const { .. } | PureExpr::Value(_) | PureExpr::Unknown { .. }
                        ) {
                            continue;
                        }
                        let key = canonicalize_expr(
                            func,
                            expr,
                            &mut intern_map,
                            &mut canon_id,
                            &mut work,
                        );
                        if let Some(&prev) = table.get(&key)
                            && prev != dst
                        {
                            let v_expr = func.value_expr(prev);
                            func.effects[eid.index()] = EffectOp::Assign { dst, expr: v_expr };
                            hits += 1;
                        } else {
                            table.insert(key, dst);
                            inserted.push(key);
                        }
                    }
                }
                stack.push(Frame::Exit(inserted));
                if let Some(children) = dom.children.get(&bb) {
                    for &c in children.iter().rev() {
                        stack.push(Frame::Enter(c));
                    }
                }
            }
        }
    }
    hits
}

fn canonicalize_expr(
    func: &MidFunc,
    root: ExprId,
    intern: &mut BTreeMap<PureExpr, u32>,
    memo: &mut FastMap<ExprId, u32>,
    work: &mut Vec<(ExprId, bool)>,
) -> u32 {
    if let Some(&id) = memo.get(&root) {
        return id;
    }
    work.clear();
    work.push((root, false));
    while let Some((id, ready)) = work.pop() {
        if memo.contains_key(&id) {
            continue;
        }
        if !ready {
            work.push((id, true));
            let base = work.len();
            func.exprs[id.index()].for_each_child(|c| {
                if !memo.contains_key(&c) {
                    work.push((c, false));
                }
            });
            work[base..].reverse();
            continue;
        }
        let cid = |e: ExprId, m: &FastMap<ExprId, u32>| ExprId(m[&e]);
        let norm = match func.exprs[id.index()].clone() {
            PureExpr::Unary { op, bits, arg } => PureExpr::Unary {
                op,
                bits,
                arg: cid(arg, memo),
            },
            PureExpr::Binary { op, bits, lhs, rhs } => {
                let mut l = cid(lhs, memo);
                let mut r = cid(rhs, memo);
                if op.is_commutative() && l > r {
                    std::mem::swap(&mut l, &mut r);
                }
                PureExpr::Binary {
                    op,
                    bits,
                    lhs: l,
                    rhs: r,
                }
            }
            PureExpr::Select {
                bits,
                cond,
                then_val,
                else_val,
            } => PureExpr::Select {
                bits,
                cond: cid(cond, memo),
                then_val: cid(then_val, memo),
                else_val: cid(else_val, memo),
            },
            PureExpr::Extract { low_bit, bits, src } => PureExpr::Extract {
                low_bit,
                bits,
                src: cid(src, memo),
            },
            PureExpr::Insert {
                low_bit,
                bits,
                dst,
                src,
            } => PureExpr::Insert {
                low_bit,
                bits,
                dst: cid(dst, memo),
                src: cid(src, memo),
            },
            PureExpr::Concat { bits, hi, lo } => PureExpr::Concat {
                bits,
                hi: cid(hi, memo),
                lo: cid(lo, memo),
            },
            PureExpr::Cast { bits, kind, src } => PureExpr::Cast {
                bits,
                kind,
                src: cid(src, memo),
            },
            PureExpr::PtrAdd {
                bits,
                base,
                index,
                stride,
            } => PureExpr::PtrAdd {
                bits,
                base: cid(base, memo),
                index: cid(index, memo),
                stride,
            },
            PureExpr::PtrSub { bits, base, offset } => PureExpr::PtrSub {
                bits,
                base: cid(base, memo),
                offset,
            },
            PureExpr::FieldAccess {
                bits,
                base,
                struct_ty,
                field_offset,
                field_name,
            } => PureExpr::FieldAccess {
                bits,
                base: cid(base, memo),
                struct_ty,
                field_offset,
                field_name,
            },
            leaf => leaf,
        };
        let next_id = intern.len() as u32;
        let sym = *intern.entry(norm).or_insert(next_id);
        memo.insert(id, sym);
    }
    memo[&root]
}

/// Eliminate dead pure effects (`Assign`, non-volatile `Load`, `LoadSlot`) and unused `PhiNode`s.
pub fn eliminate_dead_code(func: &mut MidFunc) -> usize {
    // Map every SSA value to its defining effect or phi.
    #[derive(Clone, Copy)]
    enum Producer {
        Effect(EffectId),
        Phi(BlockId, usize),
    }
    let mut producer: FastMap<ValueId, Producer> = new_fast_map();
    let mut live_effects: FastSet<EffectId> = new_fast_set();
    let mut live_phis: FastSet<(BlockId, usize)> = new_fast_set();
    let mut worklist_vals: Vec<ValueId> = Vec::new();
    let mut queued_vals: FastSet<ValueId> = new_fast_set();

    let enqueue_val = |v: ValueId, wl: &mut Vec<ValueId>, q: &mut FastSet<ValueId>| {
        if q.insert(v) {
            wl.push(v);
        }
    };

    for (&bb, block) in &func.blocks {
        for (i, phi) in block.phis.iter().enumerate() {
            producer.insert(phi.dst, Producer::Phi(bb, i));
        }
        for &eid in &block.effects {
            let eff = &func.effects[eid.index()];
            eff.for_each_def(|v| {
                producer.insert(v, Producer::Effect(eid));
            });
            let is_root = match eff {
                EffectOp::Store { .. }
                | EffectOp::Call { .. }
                | EffectOp::CallOther { .. }
                | EffectOp::StoreSlot { .. } => true,
                EffectOp::Load { volatile, .. } => *volatile,
                EffectOp::Assign { .. } | EffectOp::LoadSlot { .. } | EffectOp::Nop => false,
            };
            if is_root {
                let _ins = live_effects.insert(eid);
                let mut vs = BTreeSet::new();
                eff.for_each_expr(|e| collect_expr_vals(func, e, &mut vs));
                for v in vs {
                    enqueue_val(v, &mut worklist_vals, &mut queued_vals);
                }
            }
        }
        let mut vs = BTreeSet::new();
        block
            .term
            .for_each_expr(|e| collect_expr_vals(func, e, &mut vs));
        for v in vs {
            enqueue_val(v, &mut worklist_vals, &mut queued_vals);
        }
    }
    for &r in &func.returns {
        enqueue_val(r, &mut worklist_vals, &mut queued_vals);
    }

    while let Some(v) = worklist_vals.pop() {
        let Some(&prod) = producer.get(&v) else {
            continue;
        };
        match prod {
            Producer::Effect(eid) => {
                if live_effects.insert(eid) {
                    let mut vs = BTreeSet::new();
                    func.effects[eid.index()]
                        .for_each_expr(|e| collect_expr_vals(func, e, &mut vs));
                    for dep in vs {
                        enqueue_val(dep, &mut worklist_vals, &mut queued_vals);
                    }
                }
            }
            Producer::Phi(bb, idx) => {
                if live_phis.insert((bb, idx))
                    && let Some(phi) = func.blocks.get(&bb).and_then(|b| b.phis.get(idx))
                {
                    let deps: Vec<ValueId> = phi.incoming.iter().map(|&(_, iv)| iv).collect();
                    for dep in deps {
                        enqueue_val(dep, &mut worklist_vals, &mut queued_vals);
                    }
                }
            }
        }
    }

    let mut removed = 0usize;
    let bbs: Vec<BlockId> = func.blocks.keys().copied().collect();
    for bb in bbs {
        let block = func.blocks.get_mut(&bb).expect("block exists");
        let old_phi_len = block.phis.len();
        let mut kept_phis = Vec::with_capacity(old_phi_len);
        for (i, phi) in block.phis.drain(..).enumerate() {
            if live_phis.contains(&(bb, i)) {
                kept_phis.push(phi);
            }
        }
        removed += old_phi_len - kept_phis.len();
        block.phis = kept_phis;

        let mut kept_effs = Vec::with_capacity(block.effects.len());
        for eid in block.effects.drain(..) {
            if live_effects.contains(&eid) {
                kept_effs.push(eid);
            } else if !matches!(func.effects[eid.index()], EffectOp::Nop) {
                func.effects[eid.index()] = EffectOp::Nop;
                removed += 1;
            }
        }
        block.effects = kept_effs;
    }

    removed
}

/// Visit all SSA [`ValueId`]s referenced inside `root`, reusing caller-owned `stack` and
/// `seen` buffers (note: `seen` persists across calls for monotone whole-function scans, or
/// callers may clear `seen` between independent expressions).
pub(crate) fn collect_expr_vals_into(
    func: &MidFunc,
    root: ExprId,
    stack: &mut Vec<ExprId>,
    seen: &mut FastSet<ExprId>,
    mut emit: impl FnMut(ValueId),
) {
    stack.push(root);
    while let Some(ex) = stack.pop() {
        if !seen.insert(ex) {
            continue;
        }
        match &func.exprs[ex.index()] {
            PureExpr::Value(v) => emit(*v),
            other => other.for_each_child(|c| stack.push(c)),
        }
    }
}

/// Collect all SSA [`ValueId`]s referenced anywhere inside expression `root`.
pub fn collect_expr_vals(func: &MidFunc, root: ExprId, out: &mut BTreeSet<ValueId>) {
    let mut stack = Vec::new();
    let mut seen: FastSet<ExprId> = new_fast_set();
    collect_expr_vals_into(func, root, &mut stack, &mut seen, |v| {
        let _ins = out.insert(v);
    });
}

/// Fold arithmetic-right-shift compiler idioms:
/// - `((x >>u (w - 1)) + x) >>s 1 -> x /s 2` (signed divide-by-2 rounding toward zero).
/// - `(x << k) >>s k -> SExt(w, Trunc(w - k, x))` for `k` leaving an 8/16/32-bit sign extension.
pub(crate) fn match_ashr_idiom(
    func: &mut MidFunc,
    bits: u16,
    lhs: ExprId,
    rhs: ExprId,
    defs: &crate::opt_rules::DefExprMap,
) -> Option<ExprId> {
    let (_, sh) = crate::opt_rules::const_val(func, rhs)?;
    let lu = crate::opt_mul_div::unwrap_same_width(func, lhs, defs, 4);
    if sh == 1
        && (8..=64).contains(&bits)
        && let PureExpr::Binary {
            op: BinaryOp::Add,
            lhs: a,
            rhs: b,
            ..
        } = func.exprs[lu.index()]
    {
        let sign_shift = u128::from(bits - 1);
        let is_sign_of = |cand: ExprId, target: ExprId| -> bool {
            let cu = crate::opt_mul_div::unwrap_same_width(func, cand, defs, 4);
            let tu = crate::opt_mul_div::unwrap_same_width(func, target, defs, 4);
            matches!(
                func.exprs[cu.index()],
                PureExpr::Binary { op: BinaryOp::LShr, lhs: s, rhs: k, .. }
                    if crate::opt_rules::is_const_val(func, k, sign_shift)
                        && (crate::opt_rules::same_expr(func, s, target)
                            || crate::opt_rules::same_expr(
                                func,
                                crate::opt_mul_div::unwrap_same_width(func, s, defs, 4),
                                tu,
                            ))
            )
        };
        if is_sign_of(a, b) || is_sign_of(b, a) {
            let x = if is_sign_of(a, b) { b } else { a };
            let two = func.const_expr(bits, 2);
            return Some(func.alloc_expr(PureExpr::Binary {
                op: BinaryOp::SDiv,
                bits,
                lhs: x,
                rhs: two,
            }));
        }
    }
    if sh < u128::from(bits)
        && let PureExpr::Binary {
            op: BinaryOp::Shl,
            lhs: x,
            rhs: k2,
            ..
        } = func.exprs[lu.index()]
        && crate::opt_rules::is_const_val(func, k2, sh)
    {
        let rem = bits - (sh as u16);
        if matches!(rem, 8 | 16 | 32) {
            let tr = func.alloc_expr(PureExpr::Cast {
                bits: rem,
                kind: CastKind::Trunc,
                src: x,
            });
            return Some(func.alloc_expr(PureExpr::Cast {
                bits,
                kind: CastKind::SExt,
                src: tr,
            }));
        }
    }
    None
}

/// Fold logical zero-extension shift pairs `LShr(Shl(x, k), k)` -> `x & ((1 << (bits - k)) - 1)`
/// (e.g. RISC-V 64 `slli a5, a5, 32; srli a5, a5, 32` or `slli 48; srli 48`).
pub(crate) fn match_lshr_shl_mask(
    func: &mut MidFunc,
    bits: u16,
    lhs: ExprId,
    rhs: ExprId,
    defs: &crate::opt_rules::DefExprMap,
) -> Option<ExprId> {
    if !(8..=64).contains(&bits) {
        return None;
    }
    let (_, sh) = crate::opt_rules::const_val(func, rhs)?;
    if sh == 0 || sh >= u128::from(bits) {
        return None;
    }
    let lu = crate::opt_rules::unwrap_value(func, lhs, defs, 3);
    let PureExpr::Binary {
        op: BinaryOp::Shl,
        lhs: x,
        rhs: k2,
        ..
    } = func.exprs[lu.index()]
    else {
        return None;
    };
    if !crate::opt_rules::is_const_val(func, k2, sh) || func.expr_bits(x) != Some(bits) {
        return None;
    }
    let rem = bits - (sh as u16);
    if matches!(rem, 8 | 16 | 32) {
        let tr = func.alloc_expr(PureExpr::Cast {
            bits: rem,
            kind: CastKind::Trunc,
            src: x,
        });
        return Some(func.alloc_expr(PureExpr::Cast {
            bits,
            kind: CastKind::ZExt,
            src: tr,
        }));
    }
    let mask = func.const_expr(bits, crate::ir::bit_mask(rem));
    Some(func.alloc_expr(PureExpr::Binary {
        op: BinaryOp::BitAnd,
        bits,
        lhs: x,
        rhs: mask,
    }))
}

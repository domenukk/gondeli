//! Bounded lazy-flag expression DAG for Tier-2 cross-block dead-flag elimination (`J2`).
//!
//! Defers pure 1-byte flag writes (and their single-consumer `unique` sub-expressions, such as
//! x86 `popcnt` parity and `IntSBorrow` overflow) until either:
//! 1. Another op actually reads the flag (evaluated lazily to an SSA `Value` without bit-packing
//!    into a pinned 8-byte flag bucket),
//! 2. A later write overwrites the flag — or an internal superblock edge enters a node in
//!    `dead_in_local` after its budget check passes — in which case the deferred node is dropped
//!    with **zero** emitted host instructions, or
//! 3. A cold exit / fault / bailout / out-of-budget / SMC block executes, which materializes every
//!    deferred flag directly into `regs_ptr` (after `flush_pinned`, before `undo_vars` restore).

#![cfg(all(feature = "cranelift", not(target_family = "wasm")))]

use gndli_core::{FastMap, FastSet};

use cranelift_codegen::ir::{InstBuilder, MemFlagsData, Value, types};
use cranelift_frontend::FunctionBuilder;
use gndli_sleigh::PcodeOp;

use crate::tier2_alu::{emit_alu_vals, mask_val};
use crate::tier2_emit::emit_mem_store;

/// Hard cap on buffered lazy nodes to keep compile time and host register pressure bounded.
pub(crate) const MAX_LAZY_NODES: usize = 128;

#[derive(Clone, Copy, Debug)]
pub(crate) enum LazyNode {
    Const(u64),
    Val(Value),
    /// Captured guest register read tagged with `(offset, size, version)` so two reads of the
    /// same sub-register without an intervening write compare equal even when `mask_val` emits
    /// distinct SSA `Value`s.
    RegVal {
        val: Value,
        offset: u32,
        size: u8,
        version: u32,
    },
    Alu {
        op: PcodeOp,
        dst_size: u8,
        lhs: u16,
        lsize: u8,
        rhs: Option<(u16, u8)>,
    },
    SubPiece {
        dst_size: u8,
        src: u16,
        byte_offset: u8,
    },
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct DeferredReg {
    pub(crate) offset: u32,
    pub(crate) size: u8,
    pub(crate) node: u16,
}

/// Per-block / single-predecessor lazy-flag deferral state.
#[derive(Clone, Default)]
pub(crate) struct LazyFlags {
    nodes: Vec<LazyNode>,
    deferred_regs: Vec<DeferredReg>,
    deferred_uniques: FastMap<(u32, u8), u16>,
}

impl LazyFlags {
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.deferred_regs.is_empty() && self.deferred_uniques.is_empty()
    }

    #[inline]
    pub(crate) fn has_any_reg_in(&self, bytes: &FastSet<u32>) -> bool {
        self.deferred_regs.iter().any(|r| {
            (0..u32::from(r.size)).all(|b| {
                r.offset
                    .checked_add(b)
                    .is_some_and(|byte| bytes.contains(&byte))
            })
        })
    }

    #[inline]
    pub(crate) fn is_near_full(&self) -> bool {
        self.nodes.len() + 8 >= MAX_LAZY_NODES
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.nodes.clear();
        self.deferred_regs.clear();
        self.deferred_uniques.clear();
    }

    #[inline]
    pub(crate) fn clear_uniques(&mut self) {
        self.deferred_uniques.clear();
        if self.deferred_regs.is_empty() {
            self.nodes.clear();
        }
    }

    #[inline]
    pub(crate) fn push_node(&mut self, node: LazyNode) -> u16 {
        let folded = try_fold_cmp(&self.nodes, node).unwrap_or(node);
        let id = self.nodes.len() as u16;
        self.nodes.push(folded);
        id
    }

    #[inline]
    pub(crate) fn defer_unique(&mut self, offset: u32, size: u8, node: u16) {
        self.deferred_uniques.insert((offset, size), node);
    }

    #[inline]
    pub(crate) fn lookup_unique(&self, offset: u32, size: u8) -> Option<u16> {
        self.deferred_uniques.get(&(offset, size)).copied()
    }

    #[inline]
    pub(crate) fn remove_unique(&mut self, offset: u32, size: u8) {
        self.deferred_uniques.remove(&(offset, size));
    }

    #[inline]
    pub(crate) fn lookup_exact_reg(&self, offset: u32, size: u8) -> Option<u16> {
        self.deferred_regs
            .iter()
            .find(|r| r.offset == offset && r.size == size)
            .map(|r| r.node)
    }

    /// Returns `true` if any deferred register write overlaps `[offset, offset + size)`.
    #[inline]
    pub(crate) fn has_reg_overlap(&self, offset: u32, size: u8) -> bool {
        let end = offset.saturating_add(u32::from(size));
        self.deferred_regs
            .iter()
            .any(|r| r.offset < end && r.offset.saturating_add(u32::from(r.size)) > offset)
    }

    /// Records a deferred register write, replacing any prior entry with the exact same slice.
    /// Caller must have already materialized any *partially* overlapping deferred writes.
    pub(crate) fn defer_reg(&mut self, offset: u32, size: u8, node: u16) {
        let end = offset.saturating_add(u32::from(size));
        self.deferred_regs
            .retain(|r| !(r.offset >= offset && r.offset.saturating_add(u32::from(r.size)) <= end));
        self.deferred_regs.push(DeferredReg { offset, size, node });
    }

    /// Drops any deferred register write completely covered by `[offset, offset + size)`.
    pub(crate) fn drop_covered(&mut self, offset: u32, size: u8) {
        let end = offset.saturating_add(u32::from(size));
        self.deferred_regs
            .retain(|r| !(r.offset >= offset && r.offset.saturating_add(u32::from(r.size)) <= end));
    }

    /// Drops any deferred register write whose bytes are ALL contained in `dead_bytes`.
    pub(crate) fn drop_dead_bytes(&mut self, dead_bytes: &FastSet<u32>) {
        if dead_bytes.is_empty() || self.deferred_regs.is_empty() {
            return;
        }
        self.deferred_regs.retain(|r| {
            !(0..u32::from(r.size)).all(|b| {
                r.offset
                    .checked_add(b)
                    .is_some_and(|byte| dead_bytes.contains(&byte))
            })
        });
        if self.deferred_regs.is_empty() && self.deferred_uniques.is_empty() {
            self.nodes.clear();
        }
    }

    /// Evaluates `id` in the **current dominating** block and caches the resulting SSA `Value`
    /// inside `self.nodes` so subsequent reads (and cold exits) reuse it.
    pub(crate) fn eval_and_cache(&mut self, b: &mut FunctionBuilder<'_>, id: u16) -> Value {
        let idx = usize::from(id);
        match self.nodes[idx] {
            LazyNode::Val(v) | LazyNode::RegVal { val: v, .. } => v,
            LazyNode::Const(c) => {
                let v = b.ins().iconst(types::I64, c as i64);
                self.nodes[idx] = LazyNode::Val(v);
                v
            }
            LazyNode::Alu {
                op,
                dst_size,
                lhs,
                lsize,
                rhs,
            } => {
                let a = self.eval_and_cache(b, lhs);
                let c = rhs.map(|(rid, rsz)| (self.eval_and_cache(b, rid), rsz));
                let v = emit_alu_vals(b, op, dst_size, a, lsize, c);
                self.nodes[idx] = LazyNode::Val(v);
                v
            }
            LazyNode::SubPiece {
                dst_size,
                src,
                byte_offset,
            } => {
                let sv = self.eval_and_cache(b, src);
                let v = emit_subpiece_val(b, sv, dst_size, byte_offset);
                self.nodes[idx] = LazyNode::Val(v);
                v
            }
        }
    }

    /// Evaluates `id` without mutating `self.nodes` (safe inside non-dominating cold blocks!).
    fn eval_readonly(
        &self,
        b: &mut FunctionBuilder<'_>,
        id: u16,
        memo: &mut [Option<Value>],
    ) -> Value {
        let idx = usize::from(id);
        if let Some(v) = memo[idx] {
            return v;
        }
        let v = match self.nodes[idx] {
            LazyNode::Val(v) | LazyNode::RegVal { val: v, .. } => v,
            LazyNode::Const(c) => b.ins().iconst(types::I64, c as i64),
            LazyNode::Alu {
                op,
                dst_size,
                lhs,
                lsize,
                rhs,
            } => {
                let a = self.eval_readonly(b, lhs, memo);
                let c = rhs.map(|(rid, rsz)| (self.eval_readonly(b, rid, memo), rsz));
                emit_alu_vals(b, op, dst_size, a, lsize, c)
            }
            LazyNode::SubPiece {
                dst_size,
                src,
                byte_offset,
            } => {
                let sv = self.eval_readonly(b, src, memo);
                emit_subpiece_val(b, sv, dst_size, byte_offset)
            }
        };
        memo[idx] = Some(v);
        v
    }

    /// Materializes every deferred register write directly to `regs_ptr` (called inside a
    /// terminating cold block immediately after `flush_pinned` and before `undo_vars` restore).
    pub(crate) fn flush_to_mem(
        &self,
        b: &mut FunctionBuilder<'_>,
        regs_ptr: Value,
        flags: MemFlagsData,
    ) {
        if self.deferred_regs.is_empty() {
            return;
        }
        let mut memo = vec![None; self.nodes.len()];
        for r in &self.deferred_regs {
            let val = self.eval_readonly(b, r.node, &mut memo);
            emit_mem_store(b, flags, regs_ptr, r.offset as i32, val, r.size);
        }
    }

    /// Evaluates and removes deferred register writes overlapping `[offset, offset + size)`.
    /// Returns `(offset, size, value)` pairs for the caller to write via `env.write_reg`.
    pub(crate) fn eval_and_take_overlapping(
        &mut self,
        b: &mut FunctionBuilder<'_>,
        offset: u32,
        size: u8,
    ) -> Vec<(u32, u8, Value)> {
        if self.deferred_regs.is_empty() {
            return Vec::new();
        }
        let end = offset.saturating_add(u32::from(size));
        let mut taken = Vec::new();
        let mut i = 0usize;
        while i < self.deferred_regs.len() {
            let r = self.deferred_regs[i];
            if r.offset < end && r.offset.saturating_add(u32::from(r.size)) > offset {
                let _removed = self.deferred_regs.swap_remove(i);
                let val = self.eval_and_cache(b, r.node);
                taken.push((r.offset, r.size, val));
            } else {
                i += 1;
            }
        }
        taken
    }

    /// Evaluates and removes ALL deferred register writes (and clears the node arena when no
    /// deferred uniques remain).
    pub(crate) fn eval_and_take_all(
        &mut self,
        b: &mut FunctionBuilder<'_>,
    ) -> Vec<(u32, u8, Value)> {
        if self.deferred_regs.is_empty() {
            return Vec::new();
        }
        let regs = core::mem::take(&mut self.deferred_regs);
        let mut out = Vec::with_capacity(regs.len());
        for r in regs {
            let val = self.eval_and_cache(b, r.node);
            out.push((r.offset, r.size, val));
        }
        if self.deferred_uniques.is_empty() {
            self.nodes.clear();
        }
        out
    }

    /// Evaluates and removes all deferred `unique` writes (used when flushing near capacity).
    pub(crate) fn eval_and_take_all_uniques(
        &mut self,
        b: &mut FunctionBuilder<'_>,
    ) -> Vec<(u32, u8, Value)> {
        if self.deferred_uniques.is_empty() {
            return Vec::new();
        }
        let uniqs = core::mem::take(&mut self.deferred_uniques);
        let mut out = Vec::with_capacity(uniqs.len());
        for ((off, sz), node) in uniqs {
            let val = self.eval_and_cache(b, node);
            out.push((off, sz, val));
        }
        if self.deferred_regs.is_empty() {
            self.nodes.clear();
        }
        out
    }
}

fn peel_copy(nodes: &[LazyNode], mut id: u16) -> u16 {
    for _ in 0..8 {
        match nodes[usize::from(id)] {
            LazyNode::Alu {
                op: PcodeOp::Copy,
                dst_size,
                lhs,
                lsize,
                rhs: None,
            } if dst_size == lsize => id = lhs,
            _ => break,
        }
    }
    id
}

fn same_node(nodes: &[LazyNode], a: u16, b: u16) -> bool {
    let a = peel_copy(nodes, a);
    let b = peel_copy(nodes, b);
    if a == b {
        return true;
    }
    match (nodes[usize::from(a)], nodes[usize::from(b)]) {
        (LazyNode::Const(x), LazyNode::Const(y)) => x == y,
        (LazyNode::Val(x), LazyNode::Val(y)) => x == y,
        (
            LazyNode::RegVal {
                offset: o1,
                size: s1,
                version: v1,
                ..
            },
            LazyNode::RegVal {
                offset: o2,
                size: s2,
                version: v2,
                ..
            },
        ) => o1 == o2 && s1 == s2 && v1 == v2,
        _ => false,
    }
}

fn is_zero_const(nodes: &[LazyNode], id: u16) -> bool {
    matches!(nodes[usize::from(peel_copy(nodes, id))], LazyNode::Const(0))
}

fn match_sub(nodes: &[LazyNode], id: u16, sz: u8) -> Option<(u16, u16)> {
    match nodes[usize::from(peel_copy(nodes, id))] {
        LazyNode::Alu {
            op: PcodeOp::IntSub,
            dst_size,
            lhs,
            lsize,
            rhs: Some((rhs, rsize)),
        } if dst_size == sz && lsize == sz && rsize == sz => Some((lhs, rhs)),
        _ => None,
    }
}

fn match_sf_of_sub(nodes: &[LazyNode], id: u16) -> Option<(u16, u16, u8)> {
    match nodes[usize::from(peel_copy(nodes, id))] {
        LazyNode::Alu {
            op: PcodeOp::IntSLess,
            lhs,
            lsize,
            rhs: Some((rhs, rsize)),
            ..
        } if lsize == rsize && is_zero_const(nodes, rhs) => {
            let (a, b) = match_sub(nodes, lhs, lsize)?;
            Some((a, b, lsize))
        }
        _ => None,
    }
}

fn match_sborrow(nodes: &[LazyNode], id: u16) -> Option<(u16, u16, u8)> {
    match nodes[usize::from(peel_copy(nodes, id))] {
        LazyNode::Alu {
            op: PcodeOp::IntSBorrow,
            lhs,
            lsize,
            rhs: Some((rhs, rsize)),
            ..
        } if lsize == rsize => Some((lhs, rhs, lsize)),
        _ => None,
    }
}

fn match_cmp_eq(nodes: &[LazyNode], id: u16) -> Option<(PcodeOp, u16, u16, u8)> {
    match nodes[usize::from(peel_copy(nodes, id))] {
        LazyNode::Alu {
            op: op @ (PcodeOp::IntEqual | PcodeOp::IntNotEqual),
            lhs,
            lsize,
            rhs: Some((rhs, rsize)),
            ..
        } if lsize == rsize => {
            if is_zero_const(nodes, rhs)
                && let Some((a, b)) = match_sub(nodes, lhs, lsize)
            {
                return Some((op, a, b, lsize));
            }
            if is_zero_const(nodes, lhs)
                && let Some((a, b)) = match_sub(nodes, rhs, lsize)
            {
                return Some((op, a, b, lsize));
            }
            Some((op, lhs, rhs, lsize))
        }
        _ => None,
    }
}

fn same_pair_eq(nodes: &[LazyNode], a: u16, b: u16, x: u16, y: u16) -> bool {
    (same_node(nodes, a, x) && same_node(nodes, b, y))
        || (same_node(nodes, a, y) && same_node(nodes, b, x))
}

/// Folds SLEIGH decomposed comparison-flag idioms (`SF == OF`, `SF != OF`, `(SF != OF) || ZF`,
/// `CF || ZF`, and `BoolNegate` of comparisons) into single native `IntSLess`/`IntLess` ops
/// without disturbing the underlying deferred `CF`/`OF`/`SF`/`ZF` nodes used by cold exits.
fn try_fold_cmp(nodes: &[LazyNode], node: LazyNode) -> Option<LazyNode> {
    let LazyNode::Alu {
        op,
        dst_size: 1,
        lhs,
        rhs,
        ..
    } = node
    else {
        return None;
    };
    let mk = |new_op: PcodeOp, a: u16, b: u16, sz: u8| LazyNode::Alu {
        op: new_op,
        dst_size: 1,
        lhs: a,
        lsize: sz,
        rhs: Some((b, sz)),
    };
    if op == PcodeOp::BoolNegate && rhs.is_none() {
        return match nodes[usize::from(peel_copy(nodes, lhs))] {
            LazyNode::Alu {
                op: inner,
                lhs: a,
                lsize,
                rhs: Some((b, rsize)),
                ..
            } if lsize == rsize => match inner {
                PcodeOp::IntEqual => Some(mk(PcodeOp::IntNotEqual, a, b, lsize)),
                PcodeOp::IntNotEqual => Some(mk(PcodeOp::IntEqual, a, b, lsize)),
                PcodeOp::IntLess => Some(mk(PcodeOp::IntLessEqual, b, a, lsize)),
                PcodeOp::IntLessEqual => Some(mk(PcodeOp::IntLess, b, a, lsize)),
                PcodeOp::IntSLess => Some(mk(PcodeOp::IntSLessEqual, b, a, lsize)),
                PcodeOp::IntSLessEqual => Some(mk(PcodeOp::IntSLess, b, a, lsize)),
                _ => None,
            },
            _ => None,
        };
    }
    let (r, _) = rhs?;
    // `SF != OF` -> `a <s b`, `SF == OF` -> `b <=s a` (i.e. `a >=s b`).
    if matches!(
        op,
        PcodeOp::BoolXor | PcodeOp::IntNotEqual | PcodeOp::IntEqual
    ) {
        let pair = match_sf_of_sub(nodes, lhs)
            .and_then(|(a, b, sz)| {
                let (c, d, sz2) = match_sborrow(nodes, r)?;
                (sz == sz2 && same_node(nodes, a, c) && same_node(nodes, b, d))
                    .then_some((a, b, sz))
            })
            .or_else(|| {
                let (a, b, sz) = match_sf_of_sub(nodes, r)?;
                let (c, d, sz2) = match_sborrow(nodes, lhs)?;
                (sz == sz2 && same_node(nodes, a, c) && same_node(nodes, b, d))
                    .then_some((a, b, sz))
            });
        if let Some((a, b, sz)) = pair {
            return if op == PcodeOp::IntEqual {
                Some(mk(PcodeOp::IntSLessEqual, b, a, sz))
            } else {
                Some(mk(PcodeOp::IntSLess, a, b, sz))
            };
        }
    }
    // `(a <s b) || (a == b)` -> `a <=s b`; `(a <u b) || (a == b)` -> `a <=u b`.
    if op == PcodeOp::BoolOr {
        for (x, y) in [(lhs, r), (r, lhs)] {
            if let LazyNode::Alu {
                op: lt_op @ (PcodeOp::IntSLess | PcodeOp::IntLess),
                lhs: a,
                lsize: sz,
                rhs: Some((b, rsz)),
                ..
            } = nodes[usize::from(peel_copy(nodes, x))]
                && sz == rsz
                && let Some((PcodeOp::IntEqual, c, d, sz2)) = match_cmp_eq(nodes, y)
                && sz == sz2
                && same_pair_eq(nodes, a, b, c, d)
            {
                let le = if lt_op == PcodeOp::IntSLess {
                    PcodeOp::IntSLessEqual
                } else {
                    PcodeOp::IntLessEqual
                };
                return Some(mk(le, a, b, sz));
            }
        }
    }
    // `(b <=s a) && (a != b)` -> `b <s a`; `(b <=u a) && (a != b)` -> `b <u a`.
    if op == PcodeOp::BoolAnd {
        for (x, y) in [(lhs, r), (r, lhs)] {
            if let LazyNode::Alu {
                op: le_op @ (PcodeOp::IntSLessEqual | PcodeOp::IntLessEqual),
                lhs: a,
                lsize: sz,
                rhs: Some((b, rsz)),
                ..
            } = nodes[usize::from(peel_copy(nodes, x))]
                && sz == rsz
                && let Some((PcodeOp::IntNotEqual, c, d, sz2)) = match_cmp_eq(nodes, y)
                && sz == sz2
                && same_pair_eq(nodes, a, b, c, d)
            {
                let lt = if le_op == PcodeOp::IntSLessEqual {
                    PcodeOp::IntSLess
                } else {
                    PcodeOp::IntLess
                };
                return Some(mk(lt, a, b, sz));
            }
        }
    }
    None
}

fn emit_subpiece_val(
    b: &mut FunctionBuilder<'_>,
    src: Value,
    dst_size: u8,
    byte_offset: u8,
) -> Value {
    let shift = i64::from(byte_offset) * 8;
    if shift >= 64 {
        b.ins().iconst(types::I64, 0)
    } else {
        let shifted = if shift > 0 {
            b.ins().ushr_imm_s(src, shift)
        } else {
            src
        };
        mask_val(b, shifted, dst_size)
    }
}

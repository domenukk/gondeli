//! Bitmask and algebraic [`PatExpr`] inverse solver for [`super::SleighAssembler`].
//!
//! Converts candidate [`AsmTree`]s into concrete byte sequences (up to 16 bytes) by
//! applying each constructor's `PatBlock` constraints, algebraically inverting `PatExpr`
//! equations (including disjoint shifted `TokenField` splits for ARM/Thumb/RISC-V/MIPS
//! immediates), propagating `ContextChange::Op` forward across parent -> child nodes,
//! and executing a 2-step length fixed point for `End`/`Next2`.

use std::collections::BTreeSet;

use crate::context::{ContextState, MAX_CONTEXT_BYTES};
use crate::hash::ByteConstraint;
use crate::sla_v4::arena::NONE_U32;
use crate::sla_v4::model::{ContextChange, FieldSpec, OperandSym, PatExpr, SlaSpec, SymbolKind};

use super::sleigh_index::SleighAsmIndex;
use super::sleigh_parse::{AsmChild, AsmTree};

/// Maximum single-instruction byte width supported by the inverse solver.
pub(crate) const MAX_INST_BYTES: usize = 16;

/// Maximum number of concrete candidate byte encodings emitted per parsed tree.
pub(crate) const MAX_CANDIDATES: usize = 64;

const MAX_EXPR_DEPTH: usize = 64;
const LENGTH_FIXPOINT_STEPS: usize = 2;
const BITS_PER_WORD: u32 = 32;
const BITS_PER_U64: u32 = 64;
const BITS_PER_U128: u32 = 128;
const BYTE_MASK: u128 = 0xff;
const MAX_LEAF_INDICES: usize = 8;

/// Partial `(mask, val)` bit-constraint buffer over an instruction byte slice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct BitConstraintBuf {
    pub(super) mask: [u8; MAX_INST_BYTES],
    pub(super) val: [u8; MAX_INST_BYTES],
    pub(super) len: usize,
}

impl BitConstraintBuf {
    fn apply_byte(&mut self, offset: usize, mask: u8, val: u8) -> bool {
        if offset >= MAX_INST_BYTES {
            return false;
        }
        let masked_val = val & mask;
        let overlap = self.mask[offset] & mask;
        if ((self.val[offset] ^ masked_val) & overlap) != 0 {
            return false;
        }
        self.mask[offset] |= mask;
        self.val[offset] = (self.val[offset] & !mask) | masked_val;
        if mask != 0 {
            self.len = self.len.max(offset + 1);
        }
        true
    }

    fn apply_clause(&mut self, base_off: usize, clause: &[ByteConstraint]) -> bool {
        for c in clause {
            let Some(off) = base_off.checked_add(c.offset as usize) else {
                return false;
            };
            if !self.apply_byte(off, c.mask, c.val) {
                return false;
            }
        }
        true
    }

    fn to_bytes(self, min_len: usize, alignment: u32) -> Vec<u8> {
        let align = (alignment.max(1) as usize).min(MAX_INST_BYTES);
        let raw_len = self.len.max(min_len).min(MAX_INST_BYTES);
        let rem = raw_len % align;
        let padded = if rem == 0 {
            raw_len
        } else {
            (raw_len + align - rem).min(MAX_INST_BYTES)
        };
        let mut out = vec![0u8; padded];
        for (dst, (&m, &v)) in out.iter_mut().zip(self.mask.iter().zip(self.val.iter())) {
            *dst = v & m;
        }
        out
    }
}

/// Convert [`ContextState`] into Ghidra's big-endian bit-reversed 32-bit context words
/// (matching `sla_v4/exec.rs`).
pub(super) fn ctx_state_to_ghidra_words(ctx: ContextState) -> [u32; 4] {
    let raw = ctx.to_bytes();
    let mut rev = [0u8; MAX_CONTEXT_BYTES];
    for i in 0..MAX_CONTEXT_BYTES {
        rev[i] = raw[i].reverse_bits();
    }
    [
        u32::from_be_bytes([rev[0], rev[1], rev[2], rev[3]]),
        u32::from_be_bytes([rev[4], rev[5], rev[6], rev[7]]),
        u32::from_be_bytes([rev[8], rev[9], rev[10], rev[11]]),
        u32::from_be_bytes([rev[12], rev[13], rev[14], rev[15]]),
    ]
}

/// Solve all candidate parse trees at `addr` under `ctx_words`, returning deduplicated
/// byte vectors sorted shortest-first (capped at [`MAX_CANDIDATES`]).
pub(super) fn solve_trees(
    spec: &SlaSpec,
    index: &SleighAsmIndex,
    addr: u64,
    ctx_words: [u32; 4],
    trees: &[AsmTree],
) -> Vec<Vec<u8>> {
    let mut seen: BTreeSet<Vec<u8>> = BTreeSet::new();
    let mut out = Vec::new();
    let wordsize = index.default_wordsize.max(1);
    let inst_start = addr / wordsize;

    for tree in trees {
        if out.len() >= MAX_CANDIDATES {
            break;
        }
        let est_len = estimate_node_len(spec, tree, tree.root).clamp(1, MAX_INST_BYTES);
        let mut try_lens = vec![est_len];
        for step in 0..LENGTH_FIXPOINT_STEPS {
            let Some(&cand_len) = try_lens.get(step) else {
                break;
            };
            let inst_next = inst_start.wrapping_add((cand_len as u64) / wordsize);
            let delay_bytes = u64::from(index.max_delay).max(u64::from(index.alignment));
            let inst_next2 = if index.max_delay > 0 {
                inst_next.wrapping_add(delay_bytes / wordsize)
            } else {
                inst_next
            };
            let addrs = InstAddrs {
                start: inst_start,
                next: inst_next,
                next2: inst_next2,
            };
            let solver = Solver {
                spec,
                index,
                tree,
                addrs,
            };
            let mut results = Vec::new();
            let mut state = SolveState {
                buf: BitConstraintBuf::default(),
                ctx: ctx_words,
                ctx_known: [u32::MAX; 4],
                deferred_ctx: Vec::new(),
            };
            solver.solve_node(tree.root, 0, &mut state, &mut results);
            for res in results {
                let bytes = res.buf.to_bytes(res.total_len, index.alignment);
                if bytes.is_empty() {
                    continue;
                }
                if bytes.len() != cand_len
                    && !try_lens.contains(&bytes.len())
                    && try_lens.len() < LENGTH_FIXPOINT_STEPS
                {
                    try_lens.push(bytes.len());
                }
                if seen.insert(bytes.clone()) {
                    out.push(bytes);
                    if out.len() >= MAX_CANDIDATES {
                        break;
                    }
                }
            }
            if out.len() >= MAX_CANDIDATES {
                break;
            }
        }
    }

    out.sort_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
    out
}

fn estimate_node_len(spec: &SlaSpec, tree: &AsmTree, node_idx: usize) -> usize {
    let node = &tree.nodes[node_idx];
    let Some(SymbolKind::Subtable { constructors, .. }) =
        spec.symbols.get(node.table_id as usize).map(|s| s.kind)
    else {
        return 0;
    };
    let Some(ctor) = constructors
        .slice(&spec.arena.constructors)
        .get(node.ctor_idx as usize)
    else {
        return 0;
    };
    let op_ids = ctor.operands.slice(&spec.arena.operands);
    let mut ends = vec![0usize; op_ids.len()];
    let mut max_end = ctor.min_len as usize;
    for (i, &op_sym_id) in op_ids.iter().enumerate() {
        let Some(SymbolKind::Operand(op)) = spec.symbols.get(op_sym_id as usize).map(|s| s.kind)
        else {
            continue;
        };
        let off = compute_op_offset(op, 0, &ends);
        let child_len = match node.children.get(i) {
            Some(AsmChild::Node(cid)) => {
                estimate_node_len(spec, tree, *cid).max(op.min_len as usize)
            }
            _ => op.min_len as usize,
        };
        let end = off.saturating_add(child_len);
        ends[i] = end;
        max_end = max_end.max(end);
    }
    max_end
}

fn compute_op_offset(op: OperandSym, cur_off: usize, child_ends: &[usize]) -> usize {
    let base = if op.offset_base < 0 {
        cur_off
    } else {
        child_ends
            .get(op.offset_base as usize)
            .copied()
            .unwrap_or(cur_off)
    };
    if op.rel_offset >= 0 {
        base.saturating_add(op.rel_offset as usize)
    } else {
        base.saturating_sub(op.rel_offset.unsigned_abs() as usize)
    }
}

#[derive(Clone, Copy, Default)]
struct InstAddrs {
    start: u64,
    next: u64,
    next2: u64,
}

#[derive(Clone, Copy)]
struct ChildCtx<'a> {
    node_idx: usize,
    base_off: usize,
    min_len: usize,
    op_ids: &'a [u32],
}

#[derive(Clone, Copy)]
struct ExprCtx<'a> {
    base_off: usize,
    ctx_words: &'a [u32; 4],
    depth: usize,
}

#[derive(Clone, Copy)]
struct DeferredCtxOp {
    base_off: usize,
    word_idx: u32,
    shift: u32,
    mask: u32,
    expr: u32,
}

#[derive(Clone)]
struct SolveOut {
    buf: BitConstraintBuf,
    ctx: [u32; 4],
    ctx_known: [u32; 4],
    total_len: usize,
}

#[derive(Clone)]
struct SolveState {
    buf: BitConstraintBuf,
    ctx: [u32; 4],
    ctx_known: [u32; 4],
    deferred_ctx: Vec<DeferredCtxOp>,
}

struct Solver<'a> {
    spec: &'a SlaSpec,
    index: &'a SleighAsmIndex,
    tree: &'a AsmTree,
    addrs: InstAddrs,
}

impl Solver<'_> {
    fn solve_node(
        &self,
        node_idx: usize,
        base_off: usize,
        state: &mut SolveState,
        out: &mut Vec<SolveOut>,
    ) {
        if out.len() >= MAX_CANDIDATES || base_off >= MAX_INST_BYTES {
            return;
        }
        let node = &self.tree.nodes[node_idx];
        let Some(SymbolKind::Subtable { constructors, .. }) = self
            .spec
            .symbols
            .get(node.table_id as usize)
            .map(|s| s.kind)
        else {
            return;
        };
        let Some(ctor) = constructors
            .slice(&self.spec.arena.constructors)
            .get(node.ctor_idx as usize)
        else {
            return;
        };
        let Some(tmpl) = self
            .index
            .subtables
            .get(&node.table_id)
            .and_then(|st| st.ctors.get(node.ctor_idx as usize))
        else {
            return;
        };
        let op_ids = ctor.operands.slice(&self.spec.arena.operands);
        let changes = ctor.context_changes.slice(&self.spec.arena.context_changes);
        let min_len = ctor.min_len as usize;

        for clause in &tmpl.patterns {
            if out.len() >= MAX_CANDIDATES {
                break;
            }
            if !check_ctx_known(&clause.ctx, &state.ctx, &state.ctx_known) {
                continue;
            }
            let saved_buf = state.buf;
            let saved_ctx = state.ctx;
            let saved_known = state.ctx_known;
            let saved_deferred = state.deferred_ctx.len();
            if state.buf.apply_clause(base_off, &clause.inst) {
                let mut branch_state = state.clone();
                if !backprop_unknown_ctx(self, &clause.ctx, &mut branch_state) {
                    state.buf = saved_buf;
                    state.ctx = saved_ctx;
                    state.ctx_known = saved_known;
                    state.deferred_ctx.truncate(saved_deferred);
                    continue;
                }
                apply_context_ops(self.spec, changes, base_off, &mut branch_state, self.addrs);
                let mut child_ends = vec![0usize; op_ids.len()];
                for (i, &op_sym_id) in op_ids.iter().enumerate() {
                    if let Some(SymbolKind::Operand(op)) =
                        self.spec.symbols.get(op_sym_id as usize).map(|s| s.kind)
                    {
                        let off = compute_op_offset(op, base_off, &child_ends);
                        child_ends[i] = off.saturating_add(op.min_len as usize);
                    }
                }
                let cc = ChildCtx {
                    node_idx,
                    base_off,
                    min_len,
                    op_ids,
                };
                self.solve_children(
                    cc,
                    0,
                    &mut child_ends,
                    base_off.saturating_add(min_len),
                    &mut branch_state,
                    out,
                );
            }
            state.buf = saved_buf;
            state.ctx = saved_ctx;
            state.ctx_known = saved_known;
            state.deferred_ctx.truncate(saved_deferred);
        }
    }

    fn solve_children(
        &self,
        cc: ChildCtx<'_>,
        idx: usize,
        child_ends: &mut [usize],
        max_end: usize,
        state: &mut SolveState,
        out: &mut Vec<SolveOut>,
    ) {
        if out.len() >= MAX_CANDIDATES {
            return;
        }
        if idx >= cc.op_ids.len() {
            let total_len = max_end.saturating_sub(cc.base_off).max(cc.min_len);
            out.push(SolveOut {
                buf: state.buf,
                ctx: state.ctx,
                ctx_known: state.ctx_known,
                total_len,
            });
            return;
        }
        let op_sym_id = cc.op_ids[idx];
        let Some(SymbolKind::Operand(op)) =
            self.spec.symbols.get(op_sym_id as usize).map(|s| s.kind)
        else {
            self.solve_children(cc, idx + 1, child_ends, max_end, state, out);
            return;
        };
        let op_off = compute_op_offset(op, cc.base_off, child_ends);
        let child = self.tree.nodes[cc.node_idx]
            .children
            .get(idx)
            .cloned()
            .unwrap_or(AsmChild::Empty);
        let saved_end = child_ends[idx];

        match child {
            AsmChild::Node(cid) => {
                let mut sub_out = Vec::new();
                let saved_buf = state.buf;
                let saved_ctx = state.ctx;
                let saved_known = state.ctx_known;
                let saved_deferred = state.deferred_ctx.len();
                let mut sub_state = state.clone();
                self.solve_node(cid, op_off, &mut sub_state, &mut sub_out);
                for sub in sub_out {
                    state.buf = sub.buf;
                    state.ctx = sub.ctx;
                    state.ctx_known = sub.ctx_known;
                    let end = op_off.saturating_add(sub.total_len.max(op.min_len as usize));
                    child_ends[idx] = end;
                    self.solve_children(cc, idx + 1, child_ends, max_end.max(end), state, out);
                    if out.len() >= MAX_CANDIDATES {
                        break;
                    }
                }
                state.buf = saved_buf;
                state.ctx = saved_ctx;
                state.ctx_known = saved_known;
                state.deferred_ctx.truncate(saved_deferred);
            }
            AsmChild::Imm(val) => {
                let end = op_off.saturating_add(op.min_len as usize);
                child_ends[idx] = end;
                let targets = self.leaf_imm_expr_targets(op, val);
                for (expr_idx, target) in targets.into_iter().take(MAX_LEAF_INDICES) {
                    let saved_buf = state.buf;
                    let ec = ExprCtx {
                        base_off: op_off,
                        ctx_words: &state.ctx,
                        depth: 0,
                    };
                    if self.solve_expr(expr_idx, target, ec, &mut state.buf) {
                        self.solve_children(cc, idx + 1, child_ends, max_end.max(end), state, out);
                    }
                    state.buf = saved_buf;
                }
            }
            AsmChild::Name(ref name) => {
                let end = op_off.saturating_add(op.min_len as usize);
                child_ends[idx] = end;
                let Some(expr_and_indices) = self.leaf_name_targets(op, name) else {
                    child_ends[idx] = saved_end;
                    return;
                };
                match expr_and_indices {
                    NameTarget::Fixed => {
                        self.solve_children(cc, idx + 1, child_ends, max_end.max(end), state, out);
                    }
                    NameTarget::Indexed(expr_idx, indices) => {
                        for target in indices.into_iter().take(MAX_LEAF_INDICES) {
                            let saved_buf = state.buf;
                            let ec = ExprCtx {
                                base_off: op_off,
                                ctx_words: &state.ctx,
                                depth: 0,
                            };
                            if self.solve_expr(expr_idx, target, ec, &mut state.buf) {
                                self.solve_children(
                                    cc,
                                    idx + 1,
                                    child_ends,
                                    max_end.max(end),
                                    state,
                                    out,
                                );
                            }
                            state.buf = saved_buf;
                        }
                    }
                }
            }
            AsmChild::Empty => {
                let end = op_off.saturating_add(op.min_len as usize);
                child_ends[idx] = end;
                self.solve_children(cc, idx + 1, child_ends, max_end.max(end), state, out);
            }
        }
        child_ends[idx] = saved_end;
    }

    fn leaf_imm_expr_targets(&self, op: OperandSym, val: i64) -> Vec<(u32, i64)> {
        if op.subsym_id != NONE_U32
            && let Some(sym) = self.spec.symbols.get(op.subsym_id as usize)
        {
            match sym.kind {
                SymbolKind::Value { expr } => return vec![(expr, val)],
                SymbolKind::ValueMap { expr, .. } => {
                    if let Some(indices) = self
                        .index
                        .value_maps
                        .get(&op.subsym_id)
                        .and_then(|m| m.get(&val))
                    {
                        return indices.iter().map(|&idx| (expr, idx)).collect();
                    }
                    return Vec::new();
                }
                _ => {}
            }
        }
        if op.def_expr != NONE_U32 {
            return vec![(op.def_expr, val)];
        }
        Vec::new()
    }

    fn leaf_name_targets(&self, op: OperandSym, name: &str) -> Option<NameTarget> {
        let sym = self.spec.symbols.get(op.subsym_id as usize)?;
        match sym.kind {
            SymbolKind::Varnode { .. } => {
                let actual = self.spec.arena.str(sym.name).trim();
                actual
                    .eq_ignore_ascii_case(name)
                    .then_some(NameTarget::Fixed)
            }
            SymbolKind::VarList { expr, .. } => {
                let indices = self.index.var_lists.get(&op.subsym_id)?.get(name)?.clone();
                Some(NameTarget::Indexed(expr, indices))
            }
            SymbolKind::Name { expr, .. } => {
                let indices = self.index.name_maps.get(&op.subsym_id)?.get(name)?.clone();
                Some(NameTarget::Indexed(expr, indices))
            }
            _ => None,
        }
    }

    fn solve_expr(
        &self,
        expr_idx: u32,
        target: i64,
        ec: ExprCtx<'_>,
        buf: &mut BitConstraintBuf,
    ) -> bool {
        if ec.depth >= MAX_EXPR_DEPTH {
            return false;
        }
        let next = ExprCtx {
            depth: ec.depth + 1,
            ..ec
        };
        let arena = &self.spec.arena;
        let Some(&expr) = arena.pat_exprs.get(expr_idx as usize) else {
            return false;
        };
        match expr {
            PatExpr::TokenField(fi) => {
                let Some(&fs) = arena.fields.get(fi as usize) else {
                    return false;
                };
                write_token_field(buf, ec.base_off, fs, target)
            }
            PatExpr::ContextField(fi) => {
                let Some(&fs) = arena.fields.get(fi as usize) else {
                    return false;
                };
                read_context_field(ec.ctx_words, fs) == target
            }
            PatExpr::Const(v) => v == target,
            PatExpr::Start => (self.addrs.start as i64) == target,
            PatExpr::End => (self.addrs.next as i64) == target,
            PatExpr::Next2 => (self.addrs.next2 as i64) == target,
            PatExpr::Minus(a) => self.solve_expr(a, target.wrapping_neg(), next, buf),
            PatExpr::Not(a) => self.solve_expr(a, !target, next, buf),
            PatExpr::Plus(a, b) => {
                if let Some(va) = self.eval_const(a, next.ctx_words, next.depth) {
                    return self.solve_expr(b, target.wrapping_sub(va), next, buf);
                }
                if let Some(vb) = self.eval_const(b, next.ctx_words, next.depth) {
                    return self.solve_expr(a, target.wrapping_sub(vb), next, buf);
                }
                self.solve_disjoint_pair(a, b, target, next, buf)
            }
            PatExpr::Sub(a, b) => {
                if let Some(vb) = self.eval_const(b, next.ctx_words, next.depth) {
                    return self.solve_expr(a, target.wrapping_add(vb), next, buf);
                }
                if let Some(va) = self.eval_const(a, next.ctx_words, next.depth) {
                    return self.solve_expr(b, va.wrapping_sub(target), next, buf);
                }
                false
            }
            PatExpr::LeftShift(a, b) => {
                let Some(k_raw) = self.eval_const(b, next.ctx_words, next.depth) else {
                    return false;
                };
                if !(0..i64::from(BITS_PER_U64)).contains(&k_raw) {
                    return k_raw >= 0 && target == 0;
                }
                let k = k_raw as u32;
                if k == 0 {
                    return self.solve_expr(a, target, next, buf);
                }
                if ((target as u64) & ((1u64 << k) - 1)) != 0 {
                    return false;
                }
                let saved = *buf;
                if self.solve_expr(a, target >> k, next, buf) {
                    return true;
                }
                *buf = saved;
                self.solve_expr(a, ((target as u64) >> k) as i64, next, buf)
            }
            PatExpr::Mult(a, b) => {
                let (var, c) = if let Some(va) = self.eval_const(a, next.ctx_words, next.depth) {
                    (b, va)
                } else if let Some(vb) = self.eval_const(b, next.ctx_words, next.depth) {
                    (a, vb)
                } else {
                    return false;
                };
                if c == 0 {
                    return target == 0;
                }
                if target.checked_rem(c) != Some(0) {
                    return false;
                }
                self.solve_expr(var, target / c, next, buf)
            }
            PatExpr::Or(a, b) => {
                if let Some(va) = self.eval_const(a, next.ctx_words, next.depth) {
                    if (target & va) != va {
                        return false;
                    }
                    return self.solve_expr(b, target & !va, next, buf);
                }
                if let Some(vb) = self.eval_const(b, next.ctx_words, next.depth) {
                    if (target & vb) != vb {
                        return false;
                    }
                    return self.solve_expr(a, target & !vb, next, buf);
                }
                self.solve_disjoint_pair(a, b, target, next, buf)
            }
            PatExpr::Xor(a, b) => {
                if let Some(va) = self.eval_const(a, next.ctx_words, next.depth) {
                    return self.solve_expr(b, target ^ va, next, buf);
                }
                if let Some(vb) = self.eval_const(b, next.ctx_words, next.depth) {
                    return self.solve_expr(a, target ^ vb, next, buf);
                }
                self.solve_disjoint_pair(a, b, target, next, buf)
            }
            PatExpr::And(a, b) => {
                if let Some(mask) = self.eval_const(b, next.ctx_words, next.depth) {
                    if (target & !mask) != 0 {
                        return false;
                    }
                    return self.solve_expr(a, target, next, buf);
                }
                false
            }
            PatExpr::Operand {
                index,
                table_id,
                ctor_idx,
            } => {
                if let Some(SymbolKind::Subtable { constructors, .. }) =
                    self.spec.symbols.get(table_id as usize).map(|s| s.kind)
                    && let Some(ctor) = constructors
                        .slice(&arena.constructors)
                        .get(ctor_idx as usize)
                    && let Some(&op_sym_id) =
                        ctor.operands.slice(&arena.operands).get(index as usize)
                    && let Some(SymbolKind::Operand(op)) =
                        self.spec.symbols.get(op_sym_id as usize).map(|s| s.kind)
                {
                    let inner = unwrap_operand_sym_expr(self.spec, op);
                    if let Some(inner_expr) = inner {
                        return self.solve_expr(inner_expr, target, next, buf);
                    }
                }
                false
            }
            PatExpr::RightShift(_, _) | PatExpr::Div(_, _) => false,
        }
    }

    fn solve_disjoint_pair(
        &self,
        a: u32,
        b: u32,
        target: i64,
        ec: ExprCtx<'_>,
        buf: &mut BitConstraintBuf,
    ) -> bool {
        let ma = expr_bit_mask(self.spec, a, ec.ctx_words, ec.depth);
        let mb = expr_bit_mask(self.spec, b, ec.ctx_words, ec.depth);
        if (ma & mb) != 0 {
            return false;
        }
        let tu = target as u64;
        if (tu & !(ma | mb)) != 0 {
            return false;
        }
        let saved = *buf;
        let va = (tu & ma) as i64;
        let vb = (tu & mb) as i64;
        if self.solve_expr(a, va, ec, buf) && self.solve_expr(b, vb, ec, buf) {
            return true;
        }
        *buf = saved;
        false
    }

    fn eval_const(&self, expr_idx: u32, ctx_words: &[u32; 4], depth: usize) -> Option<i64> {
        eval_pat_const(self.spec, expr_idx, ctx_words, self.addrs, None, depth)
    }
}

enum NameTarget {
    Fixed,
    Indexed(u32, Vec<i64>),
}

fn expr_bit_mask(spec: &SlaSpec, expr_idx: u32, ctx_words: &[u32; 4], depth: usize) -> u64 {
    if depth >= MAX_EXPR_DEPTH {
        return u64::MAX;
    }
    let arena = &spec.arena;
    let Some(&expr) = arena.pat_exprs.get(expr_idx as usize) else {
        return u64::MAX;
    };
    match expr {
        PatExpr::TokenField(fi) => {
            let Some(&fs) = arena.fields.get(fi as usize) else {
                return u64::MAX;
            };
            if fs.sign_bit {
                u64::MAX
            } else {
                let width = fs.end_bit.saturating_sub(fs.start_bit).saturating_add(1);
                if width >= BITS_PER_U64 {
                    u64::MAX
                } else {
                    (1u64 << width) - 1
                }
            }
        }
        PatExpr::ContextField(fi) => arena
            .fields
            .get(fi as usize)
            .map_or(u64::MAX, |&fs| read_context_field(ctx_words, fs) as u64),
        PatExpr::Const(v) => v as u64,
        PatExpr::LeftShift(a, b) => {
            if let Some(k) =
                eval_pat_const(spec, b, ctx_words, InstAddrs::default(), None, depth + 1)
                && (0..i64::from(BITS_PER_U64)).contains(&k)
            {
                return expr_bit_mask(spec, a, ctx_words, depth + 1) << (k as u32);
            }
            u64::MAX
        }
        PatExpr::Or(a, b) | PatExpr::Xor(a, b) => {
            expr_bit_mask(spec, a, ctx_words, depth + 1)
                | expr_bit_mask(spec, b, ctx_words, depth + 1)
        }
        PatExpr::And(a, b) => {
            expr_bit_mask(spec, a, ctx_words, depth + 1)
                & expr_bit_mask(spec, b, ctx_words, depth + 1)
        }
        PatExpr::Plus(a, b) => {
            let ma = expr_bit_mask(spec, a, ctx_words, depth + 1);
            let mb = expr_bit_mask(spec, b, ctx_words, depth + 1);
            if (ma & mb) == 0 { ma | mb } else { u64::MAX }
        }
        _ => u64::MAX,
    }
}

fn write_token_field(
    buf: &mut BitConstraintBuf,
    base_off: usize,
    fs: FieldSpec,
    value: i64,
) -> bool {
    let Some(start) = base_off.checked_add(fs.start_byte as usize) else {
        return false;
    };
    let Some(end) = base_off.checked_add(fs.end_byte as usize) else {
        return false;
    };
    if end < start || end >= MAX_INST_BYTES || fs.shift >= BITS_PER_U128 {
        return false;
    }
    let width = fs.end_bit.saturating_sub(fs.start_bit).saturating_add(1);
    if width == 0 {
        return value == 0;
    }
    let (field_mask, masked_val) = if width >= BITS_PER_U64 {
        (u64::MAX, value as u64)
    } else if fs.sign_bit {
        let min = -(1i64 << (width - 1));
        let max = (1i64 << (width - 1)) - 1;
        if value < min || value > max {
            return false;
        }
        let mask = (1u64 << width) - 1;
        (mask, (value as u64) & mask)
    } else {
        let mask = (1u64 << width) - 1;
        let u = value as u64;
        if u > mask {
            return false;
        }
        (mask, u)
    };

    let raw_mask = u128::from(field_mask) << fs.shift;
    let raw_val = u128::from(masked_val) << fs.shift;
    let num_bytes = end - start + 1;
    let saved = *buf;
    for i in 0..num_bytes {
        let shift = (i * 8) as u32;
        if shift >= BITS_PER_U128 {
            break;
        }
        let bmask = ((raw_mask >> shift) & BYTE_MASK) as u8;
        let bval = ((raw_val >> shift) & BYTE_MASK) as u8;
        let byte_pos = if fs.big_endian { end - i } else { start + i };
        if !buf.apply_byte(byte_pos, bmask, bval) {
            *buf = saved;
            return false;
        }
    }
    buf.len = buf.len.max(end + 1);
    true
}

fn read_context_field(words: &[u32; 4], fs: FieldSpec) -> i64 {
    let start = fs.start_byte as usize;
    let end = fs.end_byte as usize;
    if end < start || start >= MAX_CONTEXT_BYTES {
        return 0;
    }
    let hi = end.min(MAX_CONTEXT_BYTES - 1);
    let trailing_zeros = end - hi;
    if trailing_zeros >= MAX_CONTEXT_BYTES {
        return 0;
    }
    let mut bytes = [0u8; MAX_CONTEXT_BYTES];
    for (w, &word) in words.iter().enumerate() {
        bytes[w * 4..w * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    let mut acc = 0u128;
    for &b in &bytes[start..=hi] {
        acc = (acc << 8) | u128::from(b);
    }
    acc <<= trailing_zeros * 8;
    if fs.shift < BITS_PER_U128 {
        acc >>= fs.shift;
    } else {
        acc = 0;
    }
    let width = fs.end_bit.saturating_sub(fs.start_bit).saturating_add(1);
    let val = if width >= BITS_PER_U64 {
        acc as u64
    } else {
        (acc as u64) & ((1u64 << width) - 1)
    };
    if fs.sign_bit && width > 0 && width < BITS_PER_U64 {
        let shift = BITS_PER_U64 - width;
        ((val << shift) as i64) >> shift
    } else {
        val as i64
    }
}

fn read_constrained_token_field(
    buf: &BitConstraintBuf,
    base_off: usize,
    fs: FieldSpec,
) -> Option<i64> {
    let start = base_off.checked_add(fs.start_byte as usize)?;
    let end = base_off.checked_add(fs.end_byte as usize)?;
    if end < start || end >= MAX_INST_BYTES || fs.shift >= BITS_PER_U128 {
        return None;
    }
    let mut acc_val = 0u128;
    let mut acc_mask = 0u128;
    if fs.big_endian {
        for i in start..=end {
            acc_val = (acc_val << 8) | u128::from(buf.val[i]);
            acc_mask = (acc_mask << 8) | u128::from(buf.mask[i]);
        }
    } else {
        for i in (start..=end).rev() {
            acc_val = (acc_val << 8) | u128::from(buf.val[i]);
            acc_mask = (acc_mask << 8) | u128::from(buf.mask[i]);
        }
    }
    let shifted_val = acc_val >> fs.shift;
    let shifted_mask = acc_mask >> fs.shift;
    let width = fs.end_bit.saturating_sub(fs.start_bit).saturating_add(1);
    let req_mask = if width >= BITS_PER_U64 {
        u128::from(u64::MAX)
    } else {
        (1u128 << width) - 1
    };
    if (shifted_mask & req_mask) != req_mask {
        return None;
    }
    let val = (shifted_val & req_mask) as u64;
    Some(if fs.sign_bit && width > 0 && width < BITS_PER_U64 {
        let shift = BITS_PER_U64 - width;
        ((val << shift) as i64) >> shift
    } else {
        val as i64
    })
}

fn eval_pat_const(
    spec: &SlaSpec,
    expr_idx: u32,
    ctx_words: &[u32; 4],
    addrs: InstAddrs,
    token_buf: Option<(&BitConstraintBuf, usize)>,
    depth: usize,
) -> Option<i64> {
    if depth >= MAX_EXPR_DEPTH {
        return None;
    }
    let arena = &spec.arena;
    match *arena.pat_exprs.get(expr_idx as usize)? {
        PatExpr::Const(v) => Some(v),
        PatExpr::Start => Some(addrs.start as i64),
        PatExpr::End => Some(addrs.next as i64),
        PatExpr::Next2 => Some(addrs.next2 as i64),
        PatExpr::ContextField(fi) => Some(read_context_field(
            ctx_words,
            *arena.fields.get(fi as usize)?,
        )),
        PatExpr::TokenField(fi) => {
            let (buf, base_off) = token_buf?;
            read_constrained_token_field(buf, base_off, *arena.fields.get(fi as usize)?)
        }
        PatExpr::Minus(a) => {
            Some(eval_pat_const(spec, a, ctx_words, addrs, token_buf, depth + 1)?.wrapping_neg())
        }
        PatExpr::Not(a) => Some(!eval_pat_const(
            spec,
            a,
            ctx_words,
            addrs,
            token_buf,
            depth + 1,
        )?),
        PatExpr::Plus(a, b) => Some(
            eval_pat_const(spec, a, ctx_words, addrs, token_buf, depth + 1)?.wrapping_add(
                eval_pat_const(spec, b, ctx_words, addrs, token_buf, depth + 1)?,
            ),
        ),
        PatExpr::Sub(a, b) => Some(
            eval_pat_const(spec, a, ctx_words, addrs, token_buf, depth + 1)?.wrapping_sub(
                eval_pat_const(spec, b, ctx_words, addrs, token_buf, depth + 1)?,
            ),
        ),
        PatExpr::Mult(a, b) => Some(
            eval_pat_const(spec, a, ctx_words, addrs, token_buf, depth + 1)?.wrapping_mul(
                eval_pat_const(spec, b, ctx_words, addrs, token_buf, depth + 1)?,
            ),
        ),
        PatExpr::And(a, b) => Some(
            eval_pat_const(spec, a, ctx_words, addrs, token_buf, depth + 1)?
                & eval_pat_const(spec, b, ctx_words, addrs, token_buf, depth + 1)?,
        ),
        PatExpr::Or(a, b) => Some(
            eval_pat_const(spec, a, ctx_words, addrs, token_buf, depth + 1)?
                | eval_pat_const(spec, b, ctx_words, addrs, token_buf, depth + 1)?,
        ),
        PatExpr::Xor(a, b) => Some(
            eval_pat_const(spec, a, ctx_words, addrs, token_buf, depth + 1)?
                ^ eval_pat_const(spec, b, ctx_words, addrs, token_buf, depth + 1)?,
        ),
        PatExpr::LeftShift(a, b) => {
            let lhs = eval_pat_const(spec, a, ctx_words, addrs, token_buf, depth + 1)?;
            let rhs = eval_pat_const(spec, b, ctx_words, addrs, token_buf, depth + 1)? as u32;
            Some(if rhs >= BITS_PER_U64 {
                0
            } else {
                lhs.wrapping_shl(rhs)
            })
        }
        PatExpr::RightShift(a, b) => {
            let lhs = eval_pat_const(spec, a, ctx_words, addrs, token_buf, depth + 1)?;
            let rhs = eval_pat_const(spec, b, ctx_words, addrs, token_buf, depth + 1)? as u32;
            Some(if rhs >= BITS_PER_U64 {
                if lhs < 0 { -1 } else { 0 }
            } else {
                lhs.wrapping_shr(rhs)
            })
        }
        PatExpr::Div(_, _) | PatExpr::Operand { .. } => None,
    }
}

fn check_ctx_known(
    constraints: &[ByteConstraint],
    ctx_words: &[u32; 4],
    ctx_known: &[u32; 4],
) -> bool {
    for c in constraints {
        let w = (c.offset / 4) as usize;
        let b = (c.offset % 4) as usize;
        let known = ctx_known.get(w).map_or(0xff, |word| word.to_be_bytes()[b]);
        let byte = ctx_words.get(w).map_or(0, |word| word.to_be_bytes()[b]);
        let check = c.mask & known;
        if (byte & check) != (c.val & check) {
            return false;
        }
    }
    true
}

fn backprop_unknown_ctx(
    solver: &Solver<'_>,
    constraints: &[ByteConstraint],
    state: &mut SolveState,
) -> bool {
    // Record required values for currently-unknown context bits, then try to invert
    // any deferred parent ContextChange::Op whose mask is now completely determined.
    let mut newly_set = [0u32; 4];
    for c in constraints {
        let w = (c.offset / 4) as usize;
        let b = (c.offset % 4) as usize;
        if w >= 4 {
            continue;
        }
        let shift = 24 - b * 8;
        let req_mask = u32::from(c.mask) << shift;
        let req_val = u32::from(c.val) << shift;
        let unknown_mask = req_mask & !state.ctx_known[w];
        if unknown_mask != 0 {
            state.ctx[w] = (state.ctx[w] & !unknown_mask) | (req_val & unknown_mask);
            state.ctx_known[w] |= unknown_mask;
            newly_set[w] |= unknown_mask;
        }
    }
    if newly_set == [0; 4] || state.deferred_ctx.is_empty() {
        return true;
    }
    let ops = state.deferred_ctx.clone();
    for op in ops {
        let w = op.word_idx as usize;
        if w >= 4 || (newly_set[w] & op.mask) == 0 {
            continue;
        }
        if (state.ctx_known[w] & op.mask) == op.mask && op.shift < BITS_PER_WORD {
            let target_val = i64::from((state.ctx[w] & op.mask) >> op.shift);
            let ec = ExprCtx {
                base_off: op.base_off,
                ctx_words: &state.ctx,
                depth: 0,
            };
            if !solver.solve_expr(op.expr, target_val, ec, &mut state.buf) {
                return false;
            }
        }
    }
    true
}

fn unwrap_operand_sym_expr(spec: &SlaSpec, op: OperandSym) -> Option<u32> {
    if op.subsym_id != NONE_U32
        && let Some(sym) = spec.symbols.get(op.subsym_id as usize)
    {
        match sym.kind {
            SymbolKind::Value { expr }
            | SymbolKind::Name { expr, .. }
            | SymbolKind::ValueMap { expr, .. }
            | SymbolKind::VarList { expr, .. } => return Some(expr),
            _ => {}
        }
    }
    if op.def_expr != NONE_U32 {
        return Some(op.def_expr);
    }
    None
}

fn unwrap_operand_pat_expr(spec: &SlaSpec, expr_idx: u32) -> u32 {
    if let Some(&PatExpr::Operand {
        index,
        table_id,
        ctor_idx,
    }) = spec.arena.pat_exprs.get(expr_idx as usize)
        && let Some(SymbolKind::Subtable { constructors, .. }) =
            spec.symbols.get(table_id as usize).map(|s| s.kind)
        && let Some(ctor) = constructors
            .slice(&spec.arena.constructors)
            .get(ctor_idx as usize)
        && let Some(&op_sym_id) = ctor
            .operands
            .slice(&spec.arena.operands)
            .get(index as usize)
        && let Some(SymbolKind::Operand(op)) = spec.symbols.get(op_sym_id as usize).map(|s| s.kind)
        && let Some(inner) = unwrap_operand_sym_expr(spec, op)
    {
        return inner;
    }
    expr_idx
}

fn apply_context_ops(
    spec: &SlaSpec,
    changes: &[ContextChange],
    base_off: usize,
    state: &mut SolveState,
    addrs: InstAddrs,
) {
    for change in changes {
        if let ContextChange::Op {
            word_idx,
            shift,
            mask,
            expr,
        } = *change
        {
            let w = word_idx as usize;
            if w >= 4 {
                continue;
            }
            if let Some(val) = eval_pat_const(
                spec,
                expr,
                &state.ctx,
                addrs,
                Some((&state.buf, base_off)),
                0,
            ) {
                let shifted = if shift >= BITS_PER_WORD {
                    0
                } else {
                    (val as u32).wrapping_shl(shift) & mask
                };
                state.ctx[w] = (state.ctx[w] & !mask) | shifted;
                state.ctx_known[w] |= mask;
            } else {
                let resolved_expr = unwrap_operand_pat_expr(spec, expr);
                state.ctx_known[w] &= !mask;
                state.deferred_ctx.push(DeferredCtxOp {
                    base_off,
                    word_idx,
                    shift,
                    mask,
                    expr: resolved_expr,
                });
            }
        }
    }
}

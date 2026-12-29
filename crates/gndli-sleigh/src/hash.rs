//! Deterministic BLAKE3 semantic hashing for SLEIGH constructors (`CtorSemanticHash`).
//!
//! Each [`CtorSemanticHash`] commits strictly to a constructor's matching/operand/action
//! structure and P-Code template, deliberately **excluding** display print pieces,
//! whitespace formatting, and source-span positions. Downstream lift caches can therefore
//! preserve cached lifts across display-only specification edits and invalidate only
//! constructors whose semantics actually changed.

use core::fmt;
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::model::PcodeInst;
use crate::sla_v4::arena::{NONE_U32, SlaArena};
use crate::sla_v4::model::{
    ConstTpl, ConstructTpl, Constructor, ContextChange, FieldSpec, HandleTpl, NamedTpl, OpTpl,
    PatBlock, PatExpr, SlaSpec, SymbolKind, VarnodeTpl,
};
use crate::spec_model::{SpecConstructor, SpecModel};

/// Stable identifier for a single SLEIGH constructor within a compiled specification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CtorKey {
    /// Sub-table identifier (matching keys in `ctor_semantic_hashes`).
    pub table_id: u32,
    /// Zero-based constructor index within `table_id`.
    pub ctor_idx: u32,
}

impl CtorKey {
    /// Return `(table_id, ctor_idx)` for lookup in `ctor_semantic_hashes` maps.
    #[must_use]
    pub const fn as_pair(self) -> (u32, u32) {
        (self.table_id, self.ctor_idx)
    }
}

/// 256-bit deterministic BLAKE3 digest of a single SLEIGH constructor's semantic template
/// (independent of display print pieces).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CtorSemanticHash(pub [u8; 32]);

impl CtorSemanticHash {
    /// Return the raw 32-byte digest.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Encode this digest as a 64-character lowercase hexadecimal string.
    #[must_use]
    pub fn to_hex(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(64);
        for b in self.0 {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
        out
    }

    /// Compute the semantic hash of a declarative [`SpecConstructor`], ignoring its `display`
    /// field and collapsing insignificant ASCII whitespace inside `pattern`/`actions`/`body`.
    #[must_use]
    pub fn from_spec_constructor(ctor: &SpecConstructor) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(b"gndli-ctor-sem-spec-v1\0");
        let table = ctor.table.as_deref().unwrap_or("");
        hash_len_str(&mut h, table.trim());
        hash_ws_normalized(&mut h, &ctor.pattern);
        match &ctor.actions {
            Some(actions) => {
                h.update(&[1]);
                hash_ws_normalized(&mut h, actions);
            }
            None => {
                h.update(&[0]);
            }
        }
        hash_ws_normalized(&mut h, &ctor.body);
        Self(*h.finalize().as_bytes())
    }

    /// Compute the semantic hash of a lowered flat [`PcodeInst`] slice.
    #[must_use]
    pub fn from_pcode_ops(ops: &[PcodeInst]) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(b"gndli-ctor-sem-pcode-v1\0");
        h.update(&(ops.len() as u64).to_le_bytes());
        for op in ops {
            match postcard::to_allocvec(op) {
                Ok(bytes) => {
                    h.update(&(bytes.len() as u64).to_le_bytes());
                    h.update(&bytes);
                }
                Err(err) => unreachable!("PcodeInst postcard serialization failed: {err}"),
            }
        }
        Self(*h.finalize().as_bytes())
    }
}

impl fmt::Display for CtorSemanticHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

/// Summary of constructor-level semantic differences between two specifications.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CtorSemanticDiff {
    /// Number of `(table_id, ctor_idx)` constructors with identical semantic hashes.
    pub unchanged: usize,
    /// Constructors present only in the new specification (sorted).
    pub added: Vec<(u32, u32)>,
    /// Constructors present only in the old specification (sorted).
    pub removed: Vec<(u32, u32)>,
    /// Constructors present in both specifications with different semantic hashes (sorted).
    pub changed: Vec<(u32, u32)>,
}

impl CtorSemanticDiff {
    /// Return `true` when every constructor matches semantically (display-only or no-op edit).
    #[must_use]
    pub fn is_semantically_identical(&self) -> bool {
        self.added.is_empty() && self.removed.is_empty() && self.changed.is_empty()
    }
}

/// Compute per-constructor semantic hashes for a declarative [`SpecModel`], keyed by
/// `(table_index, ctor_index)` or flat index via `0..model.constructors.len()`.
#[must_use]
pub fn hash_spec_model_constructors(model: &SpecModel) -> BTreeMap<(u32, u32), CtorSemanticHash> {
    let mut table_ids: BTreeMap<&str, u32> = BTreeMap::new();
    let mut table_counts: BTreeMap<u32, u32> = BTreeMap::new();
    let mut out = BTreeMap::new();
    for ctor in &model.constructors {
        let name = ctor.table.as_deref().unwrap_or("").trim();
        let next_tid = table_ids.len() as u32;
        let tid = *table_ids.entry(name).or_insert(next_tid);
        let cidx = table_counts.entry(tid).or_insert(0);
        let cur = *cidx;
        *cidx = cidx.saturating_add(1);
        let _prev = out.insert((tid, cur), CtorSemanticHash::from_spec_constructor(ctor));
    }
    out
}

/// Combine a sorted map of per-constructor semantic hashes into a single 256-bit digest.
#[must_use]
pub fn combine_ctor_semantic_hashes(hashes: &BTreeMap<(u32, u32), CtorSemanticHash>) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"gndli-ctor-sem-combined-v1\0");
    h.update(&(hashes.len() as u64).to_le_bytes());
    for (&(tid, cid), digest) in hashes {
        h.update(&tid.to_le_bytes());
        h.update(&cid.to_le_bytes());
        h.update(digest.as_bytes());
    }
    *h.finalize().as_bytes()
}

/// Compare two per-constructor semantic hash tables to drive surgical cache invalidation.
#[must_use]
pub fn diff_ctor_semantic_hashes(
    old: &BTreeMap<(u32, u32), CtorSemanticHash>,
    new: &BTreeMap<(u32, u32), CtorSemanticHash>,
) -> CtorSemanticDiff {
    let mut diff = CtorSemanticDiff::default();
    for (&key, old_hash) in old {
        match new.get(&key) {
            Some(new_hash) if new_hash == old_hash => diff.unchanged += 1,
            Some(_different) => diff.changed.push(key),
            None => diff.removed.push(key),
        }
    }
    for &key in new.keys() {
        if !old.contains_key(&key) {
            diff.added.push(key);
        }
    }
    diff
}

/// Single byte-level `(offset, mask, val)` bit-pattern constraint with `mask != 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct ByteConstraint {
    /// Byte offset from the start of the context register or instruction node.
    pub(crate) offset: u32,
    /// Non-zero bitmask selecting constrained bits within this byte.
    pub(crate) mask: u8,
    /// Required bit values masked by `mask` (`val == val & mask`).
    pub(crate) val: u8,
}

/// Canonical `(context, instruction)` bit-pattern disjunct for a single constructor.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct PatternClause {
    /// Sorted byte-level constraints over the Ghidra big-endian context words.
    pub(crate) ctx: Vec<ByteConstraint>,
    /// Sorted byte-level constraints over the instruction byte stream.
    pub(crate) inst: Vec<ByteConstraint>,
}

const BYTES_PER_MASK_WORD: usize = 4;
const BITS_PER_BYTE: usize = 8;
const MSB_BYTE_SHIFT: usize = 24;
const BYTE_MASK_U32: u32 = 0xff;

fn normalize_pat_block(arena: &SlaArena, pb: &PatBlock) -> Option<Vec<ByteConstraint>> {
    if pb.nonzero == 0 {
        return Some(Vec::new());
    }
    let mut out = Vec::new();
    for (word_idx, mw) in pb.masks.slice(&arena.mask_words).iter().enumerate() {
        if mw.mask == 0 && mw.val == 0 {
            continue;
        }
        let word_bytes = word_idx.checked_mul(BYTES_PER_MASK_WORD)?;
        if word_bytes > u32::MAX as usize {
            return None;
        }
        let word_bytes_u32 = pb.offset.checked_add(word_bytes as u32)?;
        for byte_idx in 0..BYTES_PER_MASK_WORD {
            let shift = MSB_BYTE_SHIFT - byte_idx * BITS_PER_BYTE;
            let mask = ((mw.mask >> shift) & BYTE_MASK_U32) as u8;
            let raw_val = ((mw.val >> shift) & BYTE_MASK_U32) as u8;
            if (raw_val & !mask) != 0 {
                return None;
            }
            if mask == 0 {
                continue;
            }
            let offset = word_bytes_u32.checked_add(byte_idx as u32)?;
            out.push(ByteConstraint {
                offset,
                mask,
                val: raw_val,
            });
        }
    }
    out.sort();
    Some(out)
}

/// Collect canonical, sorted, deduplicated [`PatternClause`] lists per `ctor_idx` from a
/// subtable's [`DecisionNode`](crate::sla_v4::model::DecisionNode) tree.
pub(crate) fn collect_subtable_patterns(
    arena: &SlaArena,
    decision: u32,
    visit_stamp: &mut [u32],
    stamp: u32,
) -> BTreeMap<u32, Vec<PatternClause>> {
    let mut out: BTreeMap<u32, Vec<PatternClause>> = BTreeMap::new();
    if decision == NONE_U32 {
        return out;
    }
    let mut stack = vec![decision];
    while let Some(node_idx) = stack.pop() {
        let Some(slot) = visit_stamp.get_mut(node_idx as usize) else {
            continue;
        };
        if *slot == stamp {
            continue;
        }
        *slot = stamp;
        let Some(node) = arena.decisions.get(node_idx as usize) else {
            continue;
        };
        if node.size == 0 {
            for pair in node.pairs.slice(&arena.pat_pairs) {
                let ctx = if pair.ctx == NONE_U32 {
                    Some(Vec::new())
                } else {
                    arena
                        .pat_blocks
                        .get(pair.ctx as usize)
                        .and_then(|pb| normalize_pat_block(arena, pb))
                };
                let inst = if pair.inst == NONE_U32 {
                    Some(Vec::new())
                } else {
                    arena
                        .pat_blocks
                        .get(pair.inst as usize)
                        .and_then(|pb| normalize_pat_block(arena, pb))
                };
                if let (Some(ctx), Some(inst)) = (ctx, inst) {
                    out.entry(pair.ctor_idx)
                        .or_default()
                        .push(PatternClause { ctx, inst });
                }
            }
        } else {
            for &child in node.children.slice(&arena.decision_children) {
                stack.push(child);
            }
        }
    }
    for clauses in out.values_mut() {
        clauses.sort();
        clauses.dedup();
    }
    out
}

fn hash_pattern_clauses(h: &mut blake3::Hasher, clauses: &[PatternClause]) {
    h.update(&(clauses.len() as u64).to_le_bytes());
    for clause in clauses {
        h.update(&(clause.ctx.len() as u64).to_le_bytes());
        for c in &clause.ctx {
            h.update(&c.offset.to_le_bytes());
            h.update(&[c.mask, c.val]);
        }
        h.update(&(clause.inst.len() as u64).to_le_bytes());
        for c in &clause.inst {
            h.update(&c.offset.to_le_bytes());
            h.update(&[c.mask, c.val]);
        }
    }
}

pub(crate) fn hash_sla_spec_constructors(spec: &SlaSpec) -> BTreeMap<(u32, u32), CtorSemanticHash> {
    let mut out = BTreeMap::new();
    let mut visit_stamp = vec![0u32; spec.arena.decisions.len()];
    let mut stamp = 0u32;
    for (tid, sym) in spec.symbols.iter().enumerate() {
        if let SymbolKind::Subtable {
            constructors,
            decision,
        } = sym.kind
        {
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                visit_stamp.fill(0);
                stamp = 1;
            }
            let patterns =
                collect_subtable_patterns(&spec.arena, decision, &mut visit_stamp, stamp);
            for (cidx, ctor) in constructors
                .slice(&spec.arena.constructors)
                .iter()
                .enumerate()
            {
                let cidx_u32 = cidx as u32;
                let clauses = patterns.get(&cidx_u32).map_or(&[][..], Vec::as_slice);
                let _prev = out.insert(
                    (tid as u32, cidx_u32),
                    hash_sla_constructor(spec, ctor, clauses),
                );
            }
        }
    }
    out
}

pub(crate) fn hash_sla_constructor(
    spec: &SlaSpec,
    ctor: &Constructor,
    patterns: &[PatternClause],
) -> CtorSemanticHash {
    let arena = &spec.arena;
    let mut h = blake3::Hasher::new();
    h.update(b"gndli-ctor-sem-sla-v2\0");
    h.update(&ctor.min_len.to_le_bytes());
    hash_pattern_clauses(&mut h, patterns);
    // Deliberately omit `ctor.print_pieces` and `ctor.first_whitespace`.
    let operands = ctor.operands.slice(&arena.operands);
    h.update(&(operands.len() as u64).to_le_bytes());
    for &op_sym_id in operands {
        if let Some(SymbolKind::Operand(op)) = spec.symbols.get(op_sym_id as usize).map(|s| s.kind)
        {
            h.update(&[1]);
            h.update(&op.rel_offset.to_le_bytes());
            h.update(&op.offset_base.to_le_bytes());
            h.update(&op.min_len.to_le_bytes());
            if op.subsym_id != NONE_U32 {
                h.update(&[1]);
                h.update(&op.subsym_id.to_le_bytes());
            } else {
                h.update(&[0]);
            }
            if op.def_expr != NONE_U32 {
                h.update(&[1]);
                hash_pat_expr(&mut h, arena, op.def_expr);
            } else {
                h.update(&[0]);
            }
        } else {
            h.update(&[0]);
            h.update(&op_sym_id.to_le_bytes());
        }
    }
    let changes = ctor.context_changes.slice(&arena.context_changes);
    h.update(&(changes.len() as u64).to_le_bytes());
    for ch in changes {
        match *ch {
            ContextChange::Op {
                word_idx,
                shift,
                mask,
                expr,
            } => {
                h.update(&[0]);
                h.update(&word_idx.to_le_bytes());
                h.update(&shift.to_le_bytes());
                h.update(&mask.to_le_bytes());
                hash_pat_expr(&mut h, arena, expr);
            }
            ContextChange::Commit {
                sym_id,
                word_idx,
                mask,
            } => {
                h.update(&[1]);
                h.update(&sym_id.to_le_bytes());
                h.update(&word_idx.to_le_bytes());
                h.update(&mask.to_le_bytes());
            }
        }
    }
    if ctor.main_tpl != NONE_U32 {
        h.update(&[1]);
        hash_construct_tpl(&mut h, arena, &arena.construct_tpls[ctor.main_tpl as usize]);
    } else {
        h.update(&[0]);
    }
    let mut named: Vec<NamedTpl> = ctor.named_tpls.slice(&arena.named_tpls).to_vec();
    named.sort_by_key(|nt| nt.section_id);
    h.update(&(named.len() as u64).to_le_bytes());
    for nt in named {
        h.update(&nt.section_id.to_le_bytes());
        hash_construct_tpl(&mut h, arena, &arena.construct_tpls[nt.tpl_idx as usize]);
    }
    CtorSemanticHash(*h.finalize().as_bytes())
}

fn hash_field_spec(h: &mut blake3::Hasher, fs: FieldSpec) {
    h.update(&fs.start_bit.to_le_bytes());
    h.update(&fs.end_bit.to_le_bytes());
    h.update(&fs.start_byte.to_le_bytes());
    h.update(&fs.end_byte.to_le_bytes());
    h.update(&fs.shift.to_le_bytes());
    h.update(&[u8::from(fs.sign_bit), u8::from(fs.big_endian)]);
}

fn hash_pat_expr(h: &mut blake3::Hasher, arena: &SlaArena, expr_idx: u32) {
    match arena.pat_exprs[expr_idx as usize] {
        PatExpr::TokenField(fi) => {
            h.update(&[0]);
            hash_field_spec(h, arena.fields[fi as usize]);
        }
        PatExpr::ContextField(fi) => {
            h.update(&[1]);
            hash_field_spec(h, arena.fields[fi as usize]);
        }
        PatExpr::Const(v) => {
            h.update(&[2]);
            h.update(&v.to_le_bytes());
        }
        PatExpr::Start => {
            h.update(&[3]);
        }
        PatExpr::End => {
            h.update(&[4]);
        }
        PatExpr::Next2 => {
            h.update(&[5]);
        }
        PatExpr::Operand {
            index,
            table_id,
            ctor_idx,
        } => {
            h.update(&[6]);
            h.update(&index.to_le_bytes());
            h.update(&table_id.to_le_bytes());
            h.update(&ctor_idx.to_le_bytes());
        }
        PatExpr::Plus(a, b) => hash_bin_pat(h, arena, 7, a, b),
        PatExpr::Sub(a, b) => hash_bin_pat(h, arena, 8, a, b),
        PatExpr::Mult(a, b) => hash_bin_pat(h, arena, 9, a, b),
        PatExpr::Div(a, b) => hash_bin_pat(h, arena, 10, a, b),
        PatExpr::LeftShift(a, b) => hash_bin_pat(h, arena, 11, a, b),
        PatExpr::RightShift(a, b) => hash_bin_pat(h, arena, 12, a, b),
        PatExpr::And(a, b) => hash_bin_pat(h, arena, 13, a, b),
        PatExpr::Or(a, b) => hash_bin_pat(h, arena, 14, a, b),
        PatExpr::Xor(a, b) => hash_bin_pat(h, arena, 15, a, b),
        PatExpr::Minus(a) => {
            h.update(&[16]);
            hash_pat_expr(h, arena, a);
        }
        PatExpr::Not(a) => {
            h.update(&[17]);
            hash_pat_expr(h, arena, a);
        }
    }
}

fn hash_bin_pat(h: &mut blake3::Hasher, arena: &SlaArena, tag: u8, a: u32, b: u32) {
    h.update(&[tag]);
    hash_pat_expr(h, arena, a);
    hash_pat_expr(h, arena, b);
}

fn hash_const_tpl(h: &mut blake3::Hasher, ct: ConstTpl) {
    match ct {
        ConstTpl::Real(v) => {
            h.update(&[0]);
            h.update(&v.to_le_bytes());
        }
        ConstTpl::Handle {
            index,
            select,
            plus,
        } => {
            h.update(&[1]);
            h.update(&index.to_le_bytes());
            h.update(&[select]);
            h.update(&plus.to_le_bytes());
        }
        ConstTpl::Start => {
            h.update(&[2]);
        }
        ConstTpl::Next => {
            h.update(&[3]);
        }
        ConstTpl::Next2 => {
            h.update(&[4]);
        }
        ConstTpl::CurSpace => {
            h.update(&[5]);
        }
        ConstTpl::CurSpaceSize => {
            h.update(&[6]);
        }
        ConstTpl::SpaceId(id) => {
            h.update(&[7]);
            h.update(&id.to_le_bytes());
        }
        ConstTpl::Relative(v) => {
            h.update(&[8]);
            h.update(&v.to_le_bytes());
        }
        ConstTpl::FlowRef => {
            h.update(&[9]);
        }
        ConstTpl::FlowRefSize => {
            h.update(&[10]);
        }
        ConstTpl::FlowDest => {
            h.update(&[11]);
        }
        ConstTpl::FlowDestSize => {
            h.update(&[12]);
        }
    }
}

fn hash_varnode_tpl(h: &mut blake3::Hasher, vn: VarnodeTpl) {
    hash_const_tpl(h, vn.space);
    hash_const_tpl(h, vn.offset);
    hash_const_tpl(h, vn.size);
}

fn hash_handle_tpl(h: &mut blake3::Hasher, hand: HandleTpl) {
    hash_const_tpl(h, hand.space);
    hash_const_tpl(h, hand.size);
    hash_const_tpl(h, hand.ptr_space);
    hash_const_tpl(h, hand.ptr_offset);
    hash_const_tpl(h, hand.ptr_size);
    hash_const_tpl(h, hand.temp_space);
    hash_const_tpl(h, hand.temp_offset);
}

fn hash_op_tpl(h: &mut blake3::Hasher, arena: &SlaArena, op: &OpTpl) {
    h.update(&op.code.to_le_bytes());
    if op.output != NONE_U32 {
        h.update(&[1]);
        hash_varnode_tpl(
            h,
            arena.unpack_varnode(arena.varnode_tpls[op.output as usize]),
        );
    } else {
        h.update(&[0]);
    }
    let inputs = op.inputs.slice(&arena.varnode_tpls);
    h.update(&(inputs.len() as u64).to_le_bytes());
    for &inp in inputs {
        hash_varnode_tpl(h, arena.unpack_varnode(inp));
    }
}

fn hash_construct_tpl(h: &mut blake3::Hasher, arena: &SlaArena, tpl: &ConstructTpl) {
    h.update(&tpl.delay_slot.to_le_bytes());
    h.update(&tpl.num_labels.to_le_bytes());
    h.update(&tpl.section_id.to_le_bytes());
    if tpl.result != NONE_U32 {
        h.update(&[1]);
        hash_handle_tpl(
            h,
            arena.unpack_handle(arena.handle_tpls[tpl.result as usize]),
        );
    } else {
        h.update(&[0]);
    }
    let ops = tpl.ops.slice(&arena.op_tpls);
    h.update(&(ops.len() as u64).to_le_bytes());
    for op in ops {
        hash_op_tpl(h, arena, op);
    }
}

pub(crate) fn hash_len_str(h: &mut blake3::Hasher, s: &str) {
    h.update(&(s.len() as u64).to_le_bytes());
    h.update(s.as_bytes());
}

fn hash_ws_normalized(h: &mut blake3::Hasher, s: &str) {
    let mut parts = s.split_whitespace();
    let mut normalized = String::with_capacity(s.len());
    if let Some(first) = parts.next() {
        normalized.push_str(first);
        for part in parts {
            normalized.push(' ');
            normalized.push_str(part);
        }
    }
    hash_len_str(h, &normalized);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_ctor(display: &str, body: &str) -> SpecConstructor {
        SpecConstructor {
            table: None,
            display: display.to_string(),
            pattern: "opc=0x01; reg".to_string(),
            actions: Some("tmp = inst_next + 4;".to_string()),
            body: body.to_string(),
        }
    }

    #[test]
    fn display_only_change_preserves_semantic_hash() {
        let a = sample_ctor("mov r0, r1", "r0 = r1;");
        let b = sample_ctor("MOV.W   r0,   r1", "r0 =   r1;");
        let c = sample_ctor("mov r0, r1", "r0 = r1 + 1;");
        assert_eq!(
            CtorSemanticHash::from_spec_constructor(&a),
            CtorSemanticHash::from_spec_constructor(&b)
        );
        assert_ne!(
            CtorSemanticHash::from_spec_constructor(&a),
            CtorSemanticHash::from_spec_constructor(&c)
        );
    }

    #[test]
    fn diff_identifies_only_changed_added_removed() {
        let mut old = BTreeMap::new();
        let h1 = CtorSemanticHash::from_spec_constructor(&sample_ctor("a", "r0 = 1;"));
        let h2 = CtorSemanticHash::from_spec_constructor(&sample_ctor("b", "r0 = 2;"));
        let h2_new = CtorSemanticHash::from_spec_constructor(&sample_ctor("b", "r0 = 3;"));
        let h3 = CtorSemanticHash::from_spec_constructor(&sample_ctor("c", "r0 = 4;"));
        let h4 = CtorSemanticHash::from_spec_constructor(&sample_ctor("d", "r0 = 5;"));
        old.insert((0, 0), h1);
        old.insert((0, 1), h2);
        old.insert((0, 2), h3);
        let mut new = BTreeMap::new();
        new.insert((0, 0), h1);
        new.insert((0, 1), h2_new);
        new.insert((0, 3), h4);
        let diff = diff_ctor_semantic_hashes(&old, &new);
        assert!(!diff.is_semantically_identical());
        assert_eq!(diff.unchanged, 1);
        assert_eq!(diff.changed, vec![(0, 1)]);
        assert_eq!(diff.removed, vec![(0, 2)]);
        assert_eq!(diff.added, vec![(0, 3)]);
    }

    #[test]
    fn sla_ctor_hash_changes_when_decision_pattern_changes() {
        use crate::sla_v4::arena::{SlaArena, Span};
        use crate::sla_v4::model::{DecisionNode, MaskWord, PatPair, SlaSymbol};

        let make_spec = |opcode_byte: u8| -> SlaSpec {
            let mut arena = SlaArena::default();
            arena.mask_words.push(MaskWord {
                mask: 0xff00_0000,
                val: u32::from(opcode_byte) << 24,
            });
            arena.pat_blocks.push(PatBlock {
                offset: 0,
                nonzero: 1,
                masks: Span { start: 0, len: 1 },
            });
            arena.pat_pairs.push(PatPair {
                ctx: NONE_U32,
                inst: 0,
                ctor_idx: 0,
            });
            arena.decisions.push(DecisionNode {
                start_bit: 0,
                size: 0,
                pairs: Span { start: 0, len: 1 },
                children: Span::EMPTY,
                context_decision: false,
            });
            arena.constructors.push(Constructor {
                operands: Span::EMPTY,
                print_pieces: Span::EMPTY,
                context_changes: Span::EMPTY,
                named_tpls: Span::EMPTY,
                first_whitespace: -1,
                min_len: 1,
                main_tpl: NONE_U32,
            });
            let name = arena.push_str("instruction").expect("str");
            SlaSpec {
                big_endian: false,
                alignment: 1,
                unique_base: 0,
                unique_mask: 0,
                max_delay: 0,
                num_sections: 0,
                raw_spaces: Vec::new(),
                spaces: Vec::new(),
                default_space_raw: 1,
                registers: Vec::new(),
                context_fields: Vec::new(),
                context_len: 0,
                user_ops: Vec::new(),
                symbols: vec![SlaSymbol {
                    name,
                    scope: 0,
                    kind: SymbolKind::Subtable {
                        constructors: Span { start: 0, len: 1 },
                        decision: 0,
                    },
                }],
                arena,
                root_subtable_id: 0,
            }
        };

        let h_a = hash_sla_spec_constructors(&make_spec(0x90));
        let h_b = hash_sla_spec_constructors(&make_spec(0xc3));
        assert_eq!(h_a.len(), 1);
        assert_ne!(h_a[&(0, 0)], h_b[&(0, 0)]);
        assert_eq!(h_a, hash_sla_spec_constructors(&make_spec(0x90)));

        // Unsatisfiable PatBlock (`mask == 0 && val != 0`) must be dropped rather than
        // treated as an unconstrained wildcard clause.
        let mut unsat_spec = make_spec(0x90);
        unsat_spec.arena.mask_words[0] = MaskWord {
            mask: 0x0000_0000,
            val: 0x0100_0000,
        };
        let mut visit = vec![0u32; unsat_spec.arena.decisions.len()];
        let pats = collect_subtable_patterns(&unsat_spec.arena, 0, &mut visit, 1);
        assert!(
            pats.is_empty(),
            "unsatisfiable PatBlock must yield 0 clauses"
        );
    }
}

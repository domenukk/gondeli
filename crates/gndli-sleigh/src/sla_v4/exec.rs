//! Clean-room `.sla` v4 instruction matching, disassembly formatting, and P-Code emission.

use gndli_core::Address;

use crate::backend::{RawContextEffect, RawDecoded};
use crate::context::{ContextState, MAX_CONTEXT_BYTES};
use crate::error::SleighError;
use crate::hash::CtorKey;
use crate::sla_v4::arena::{NONE_U32, SlaArena, Span};
use crate::sla_v4::lut::RootLut16Table;
use crate::sla_v4::model::{
    Constructor, ContextChange, FieldSpec, MaskWord, OperandSym, PatBlock, PatExpr, PatPair,
    SlaSpec, SymbolKind,
};

/// Maximum recursion depth for constructor resolution / P-Code emission.
pub(super) const MAX_EXEC_DEPTH: usize = 128;

/// Resolved operand handle during P-Code construction.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct FixedHandle {
    /// Raw target space index (`0` = `const`), or `None` if unassigned.
    pub space: Option<u32>,
    /// Varnode width in bytes.
    pub size: u32,
    /// When `Some`, the handle is dynamic (pointer stored in `offset_space:offset_offset`).
    pub offset_space: Option<u32>,
    /// Byte offset (static) or pointer offset (dynamic).
    pub offset_offset: u64,
    /// Pointer width in bytes when dynamic.
    pub offset_size: u32,
    /// Scratch space holding the dereferenced value when dynamic.
    pub temp_space: u32,
    /// Scratch offset holding the dereferenced value when dynamic.
    pub temp_offset: u64,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum NodeKind {
    Subtable {
        table_id: u32,
        ctor_idx: u32,
        /// Span into [`ParseTree::child_pool`].
        children: Span,
    },
    Leaf {
        op_sym_id: u32,
    },
}

#[derive(Clone, Debug)]
pub(super) struct ConstructNode {
    pub parent: Option<usize>,
    pub offset: usize,
    pub length: usize,
    pub kind: NodeKind,
    pub handle: FixedHandle,
}

#[derive(Clone, Copy, Debug)]
struct PendingCommit {
    node_idx: usize,
    sym_id: u32,
    word_idx: u32,
    mask: u32,
    val_word: u32,
}

pub(super) struct ParseTree<'a> {
    pub spec: &'a SlaSpec,
    root_lut: Option<&'a RootLut16Table>,
    pub addr: Address,
    pub bytes: &'a [u8],
    pub ctx_words: [u32; 4],
    pub nodes: Vec<ConstructNode>,
    pub child_pool: Vec<usize>,
    pub root_idx: usize,
    commits: Vec<PendingCommit>,
    pub inst_start: u64,
    pub inst_next: u64,
    pub inst_next2: u64,
}

impl<'a> ParseTree<'a> {
    fn resolve(
        spec: &'a SlaSpec,
        root_lut: Option<&'a RootLut16Table>,
        addr: Address,
        base_offset: usize,
        bytes: &'a [u8],
        ctx_words: [u32; 4],
    ) -> Result<Self, SleighError> {
        let wordsize = spec
            .raw_space(spec.default_space_raw)
            .map_or(1, |s| u64::from(s.wordsize.max(1)));
        let inst_start = addr.offset / wordsize;
        let mut tree = Self {
            spec,
            root_lut,
            addr,
            bytes,
            ctx_words,
            nodes: Vec::with_capacity(16),
            child_pool: Vec::with_capacity(32),
            root_idx: 0,
            commits: Vec::new(),
            inst_start,
            inst_next: inst_start,
            inst_next2: inst_start,
        };
        let root_idx = tree.resolve_subtable(spec.root_subtable_id, None, base_offset, 0)?;
        tree.root_idx = root_idx;
        let root_len = tree.nodes[root_idx].length as u64;
        let end_off = (base_offset as u64).checked_add(root_len);
        if root_len == 0 || end_off.is_none_or(|e| e > bytes.len() as u64) {
            return Err(SleighError::NoMatch {
                addr,
                available: bytes.len().saturating_sub(base_offset),
            });
        }
        tree.inst_next = inst_start.wrapping_add(root_len / wordsize);
        tree.inst_next2 = tree.inst_next;
        Ok(tree)
    }

    fn resolve_subtable(
        &mut self,
        table_id: u32,
        parent: Option<usize>,
        offset: usize,
        depth: usize,
    ) -> Result<usize, SleighError> {
        if depth >= MAX_EXEC_DEPTH {
            return Err(SleighError::Decode {
                addr: self.addr,
                detail: "constructor resolution exceeded recursion depth".to_string(),
            });
        }
        let Some(SymbolKind::Subtable {
            constructors,
            decision,
        }) = self.spec.symbols.get(table_id as usize).map(|s| s.kind)
        else {
            return Err(SleighError::Decode {
                addr: self.addr,
                detail: format!("symbol {table_id} is not a subtable"),
            });
        };
        let arena = &self.spec.arena;
        let Some(ctor_idx) = (if table_id == self.spec.root_subtable_id
            && let Some(lut) = self.root_lut
        {
            lut.lookup(arena, &self.ctx_words, self.bytes, offset)
        } else {
            if decision == NONE_U32 {
                return Err(SleighError::NoMatch {
                    addr: self.addr,
                    available: self.bytes.len().saturating_sub(offset),
                });
            }
            match_decision_node(arena, decision, &self.ctx_words, self.bytes, offset)
        }) else {
            return Err(SleighError::NoMatch {
                addr: self.addr,
                available: self.bytes.len().saturating_sub(offset),
            });
        };
        let Some(ctor) = constructors
            .slice(&arena.constructors)
            .get(ctor_idx as usize)
        else {
            return Err(SleighError::Decode {
                addr: self.addr,
                detail: format!("constructor index {ctor_idx} out of range"),
            });
        };

        let ctor_operands = ctor.operands.slice(&arena.operands);
        let node_idx = self.nodes.len();
        let num_ops = ctor_operands.len();
        let child_start = self.child_pool.len();
        let (Ok(start_u32), Ok(len_u32)) = (u32::try_from(child_start), u32::try_from(num_ops))
        else {
            return Err(SleighError::Decode {
                addr: self.addr,
                detail: "parse tree child pool exceeded u32".to_string(),
            });
        };
        let child_span = Span {
            start: start_u32,
            len: len_u32,
        };
        self.nodes.push(ConstructNode {
            parent,
            offset,
            length: ctor.min_len as usize,
            kind: NodeKind::Subtable {
                table_id,
                ctor_idx,
                children: child_span,
            },
            handle: FixedHandle::default(),
        });

        // Pre-populate operand leaf/offset placeholders so context ops referencing operands work.
        self.child_pool.reserve(num_ops);
        for &op_sym_id in ctor_operands {
            let op_off =
                self.compute_operand_offset(op_sym_id, offset, child_start, self.child_pool.len());
            let op_min = match self.operand_sym(op_sym_id) {
                Some(op) => op.min_len as usize,
                None => 0,
            };
            let cid = self.nodes.len();
            self.nodes.push(ConstructNode {
                parent: Some(node_idx),
                offset: op_off,
                length: op_min,
                kind: NodeKind::Leaf { op_sym_id },
                handle: FixedHandle::default(),
            });
            self.child_pool.push(cid);
        }
        let child_end = child_start + num_ops;

        // Apply constructor context actions before descending into operand subtables.
        for change in ctor.context_changes.slice(&arena.context_changes) {
            match *change {
                ContextChange::Op {
                    word_idx,
                    shift,
                    mask,
                    expr,
                } => {
                    let val = self.eval_expr(expr, node_idx, depth + 1)?;
                    let w = word_idx as usize;
                    if w < 4 {
                        let shifted = if shift >= 32 {
                            0
                        } else {
                            (val as u32).wrapping_shl(shift) & mask
                        };
                        self.ctx_words[w] = (self.ctx_words[w] & !mask) | shifted;
                    }
                }
                ContextChange::Commit {
                    sym_id,
                    word_idx,
                    mask,
                } => {
                    let w = word_idx as usize;
                    let val_word = if w < 4 { self.ctx_words[w] & mask } else { 0 };
                    self.commits.push(PendingCommit {
                        node_idx,
                        sym_id,
                        word_idx,
                        mask,
                        val_word,
                    });
                }
            }
        }

        // Now resolve each operand subtable / leaf in order.
        let mut max_end = offset.saturating_add(ctor.min_len as usize);
        for (i, &op_sym_id) in ctor_operands.iter().enumerate() {
            let op_off = self.compute_operand_offset(op_sym_id, offset, child_start, child_end);
            let subsym_id = self
                .operand_sym(op_sym_id)
                .map_or(NONE_U32, |o| o.subsym_id);
            let is_subtable = subsym_id != NONE_U32
                && matches!(
                    self.spec.symbols.get(subsym_id as usize).map(|s| &s.kind),
                    Some(SymbolKind::Subtable { .. })
                );
            if is_subtable {
                let resolved =
                    self.resolve_subtable(subsym_id, Some(node_idx), op_off, depth + 1)?;
                let end = self.nodes[resolved]
                    .offset
                    .saturating_add(self.nodes[resolved].length);
                max_end = max_end.max(end);
                self.child_pool[child_start + i] = resolved;
            } else {
                let cid = self.child_pool[child_start + i];
                let min_len = self
                    .operand_sym(op_sym_id)
                    .map_or(0, |o| o.min_len as usize);
                self.nodes[cid].offset = op_off;
                self.nodes[cid].length = min_len;
                max_end = max_end.max(op_off.saturating_add(min_len));
            }
        }

        self.nodes[node_idx].length = max_end.saturating_sub(offset);
        if max_end > self.bytes.len() {
            return Err(SleighError::NoMatch {
                addr: self.addr,
                available: self.bytes.len().saturating_sub(offset),
            });
        }
        Ok(node_idx)
    }

    fn compute_operand_offset(
        &self,
        op_sym_id: u32,
        cur_off: usize,
        child_start: usize,
        child_end: usize,
    ) -> usize {
        let Some(op) = self.operand_sym(op_sym_id) else {
            return cur_off;
        };
        let base = if op.offset_base < 0 {
            cur_off
        } else {
            let bidx = op.offset_base as usize;
            if let Some(&cid) = self.child_pool[child_start..child_end].get(bidx) {
                self.nodes[cid]
                    .offset
                    .saturating_add(self.nodes[cid].length)
            } else {
                cur_off
            }
        };
        if op.rel_offset >= 0 {
            base.saturating_add(op.rel_offset as usize)
        } else {
            base.saturating_sub(op.rel_offset.unsigned_abs() as usize)
        }
    }

    #[inline]
    pub(super) fn child_at(&self, node_idx: usize, op_idx: u32) -> Option<usize> {
        match self.nodes[node_idx].kind {
            NodeKind::Subtable { children, .. } => children
                .slice(&self.child_pool)
                .get(op_idx as usize)
                .copied(),
            NodeKind::Leaf { .. } => None,
        }
    }

    pub(super) fn operand_sym(&self, id: u32) -> Option<&'a OperandSym> {
        match self.spec.symbols.get(id as usize).map(|s| &s.kind) {
            Some(SymbolKind::Operand(op)) => Some(op),
            _ => None,
        }
    }

    pub(super) fn ctor_of(&self, node_idx: usize) -> Option<&'a Constructor> {
        let NodeKind::Subtable {
            table_id, ctor_idx, ..
        } = self.nodes.get(node_idx)?.kind
        else {
            return None;
        };
        let SymbolKind::Subtable { constructors, .. } =
            self.spec.symbols.get(table_id as usize)?.kind
        else {
            return None;
        };
        constructors
            .slice(&self.spec.arena.constructors)
            .get(ctor_idx as usize)
    }

    pub(super) fn eval_expr(
        &self,
        expr_idx: u32,
        node_idx: usize,
        depth: usize,
    ) -> Result<i64, SleighError> {
        if depth >= MAX_EXEC_DEPTH {
            return Err(SleighError::Decode {
                addr: self.addr,
                detail: "pattern expression exceeded recursion depth".to_string(),
            });
        }
        let arena = &self.spec.arena;
        let base_off = self.nodes[node_idx].offset;
        match arena.pat_exprs[expr_idx as usize] {
            PatExpr::Const(v) => Ok(v),
            PatExpr::Start => Ok(self.inst_start as i64),
            PatExpr::End => Ok(self.inst_next as i64),
            PatExpr::Next2 => Ok(self.inst_next2 as i64),
            PatExpr::TokenField(fi) => {
                let raw = read_token_field(self.bytes, base_off, arena.fields[fi as usize]).ok_or(
                    SleighError::NoMatch {
                        addr: self.addr,
                        available: self.bytes.len().saturating_sub(base_off),
                    },
                )?;
                Ok(raw)
            }
            PatExpr::ContextField(fi) => Ok(read_context_field(
                &self.ctx_words,
                arena.fields[fi as usize],
            )),
            PatExpr::Operand {
                index,
                table_id,
                ctor_idx,
            } => {
                let owner_idx = match &self.nodes[node_idx].kind {
                    NodeKind::Subtable { .. } => node_idx,
                    NodeKind::Leaf { .. } => self.nodes[node_idx].parent.unwrap_or(node_idx),
                };
                let child_idx = match self.nodes[owner_idx].kind {
                    NodeKind::Subtable { children, .. } => *children
                        .slice(&self.child_pool)
                        .get(index as usize)
                        .ok_or_else(|| SleighError::Decode {
                            addr: self.addr,
                            detail: format!("operand_exp index {index} out of bounds"),
                        })?,
                    NodeKind::Leaf { .. } => node_idx,
                };
                if let Some(SymbolKind::Subtable { constructors, .. }) =
                    self.spec.symbols.get(table_id as usize).map(|s| s.kind)
                    && let Some(ctor) = constructors
                        .slice(&arena.constructors)
                        .get(ctor_idx as usize)
                    && let Some(&op_sym_id) =
                        ctor.operands.slice(&arena.operands).get(index as usize)
                {
                    return self.eval_operand_sym(op_sym_id, child_idx, depth + 1);
                }
                if let NodeKind::Leaf { op_sym_id } = self.nodes[child_idx].kind {
                    return self.eval_operand_sym(op_sym_id, child_idx, depth + 1);
                }
                Ok(0)
            }
            PatExpr::Minus(a) => Ok(self.eval_expr(a, node_idx, depth + 1)?.wrapping_neg()),
            PatExpr::Not(a) => Ok(!self.eval_expr(a, node_idx, depth + 1)?),
            PatExpr::Plus(a, b) => Ok(self
                .eval_expr(a, node_idx, depth + 1)?
                .wrapping_add(self.eval_expr(b, node_idx, depth + 1)?)),
            PatExpr::Sub(a, b) => Ok(self
                .eval_expr(a, node_idx, depth + 1)?
                .wrapping_sub(self.eval_expr(b, node_idx, depth + 1)?)),
            PatExpr::Mult(a, b) => Ok(self
                .eval_expr(a, node_idx, depth + 1)?
                .wrapping_mul(self.eval_expr(b, node_idx, depth + 1)?)),
            PatExpr::Div(a, b) => {
                let lhs = self.eval_expr(a, node_idx, depth + 1)?;
                let rhs = self.eval_expr(b, node_idx, depth + 1)?;
                Ok(if rhs == 0 { 0 } else { lhs.wrapping_div(rhs) })
            }
            PatExpr::LeftShift(a, b) => {
                let lhs = self.eval_expr(a, node_idx, depth + 1)?;
                let rhs = self.eval_expr(b, node_idx, depth + 1)? as u32;
                Ok(if rhs >= 64 { 0 } else { lhs.wrapping_shl(rhs) })
            }
            PatExpr::RightShift(a, b) => {
                let lhs = self.eval_expr(a, node_idx, depth + 1)?;
                let rhs = self.eval_expr(b, node_idx, depth + 1)? as u32;
                Ok(if rhs >= 64 {
                    if lhs < 0 { -1 } else { 0 }
                } else {
                    lhs.wrapping_shr(rhs)
                })
            }
            PatExpr::And(a, b) => {
                Ok(self.eval_expr(a, node_idx, depth + 1)?
                    & self.eval_expr(b, node_idx, depth + 1)?)
            }
            PatExpr::Or(a, b) => {
                Ok(self.eval_expr(a, node_idx, depth + 1)?
                    | self.eval_expr(b, node_idx, depth + 1)?)
            }
            PatExpr::Xor(a, b) => {
                Ok(self.eval_expr(a, node_idx, depth + 1)?
                    ^ self.eval_expr(b, node_idx, depth + 1)?)
            }
        }
    }

    fn eval_operand_sym(
        &self,
        op_sym_id: u32,
        node_idx: usize,
        depth: usize,
    ) -> Result<i64, SleighError> {
        let Some(op) = self.operand_sym(op_sym_id) else {
            return Ok(0);
        };
        let arena = &self.spec.arena;
        if op.subsym_id != NONE_U32 {
            match self.spec.symbols.get(op.subsym_id as usize).map(|s| s.kind) {
                Some(SymbolKind::Value { expr }) => {
                    return self.eval_expr(expr, node_idx, depth + 1);
                }
                Some(SymbolKind::Context { field_idx, .. }) => {
                    return Ok(read_context_field(
                        &self.ctx_words,
                        arena.fields[field_idx as usize],
                    ));
                }
                Some(SymbolKind::ValueMap { expr, values }) => {
                    let idx = self.eval_expr(expr, node_idx, depth + 1)? as usize;
                    return Ok(values
                        .slice(&arena.value_maps)
                        .get(idx)
                        .copied()
                        .unwrap_or(0));
                }
                Some(SymbolKind::Name { expr, .. }) | Some(SymbolKind::VarList { expr, .. }) => {
                    return self.eval_expr(expr, node_idx, depth + 1);
                }
                Some(SymbolKind::Start) => return Ok(self.inst_start as i64),
                Some(SymbolKind::End) => return Ok(self.inst_next as i64),
                Some(SymbolKind::Next2) => return Ok(self.inst_next2 as i64),
                Some(SymbolKind::Varnode { offset, .. }) => return Ok(offset as i64),
                _ => {}
            }
        }
        if op.def_expr != NONE_U32 {
            return self.eval_expr(op.def_expr, node_idx, depth + 1);
        }
        Ok(0)
    }

    pub(super) fn resolve_leaf_handle(
        &self,
        sym_id: u32,
        node_idx: usize,
        depth: usize,
    ) -> Result<FixedHandle, SleighError> {
        let Some(sym) = self.spec.symbols.get(sym_id as usize) else {
            return Ok(FixedHandle::default());
        };
        let default_sp = self.spec.default_space_raw;
        let wordsize = self
            .spec
            .raw_space(default_sp)
            .map_or(1, |s| u64::from(s.wordsize.max(1)));
        let arena = &self.spec.arena;
        match sym.kind {
            SymbolKind::Varnode {
                raw_space,
                offset,
                size,
            } => Ok(FixedHandle {
                space: Some(raw_space),
                size,
                offset_space: None,
                offset_offset: offset,
                ..FixedHandle::default()
            }),
            SymbolKind::Value { expr } => {
                let v = self.eval_expr(expr, node_idx, depth + 1)? as u64;
                Ok(FixedHandle {
                    space: Some(0),
                    size: 0,
                    offset_space: None,
                    offset_offset: v,
                    ..FixedHandle::default()
                })
            }
            SymbolKind::Context { field_idx, .. } => {
                let v =
                    read_context_field(&self.ctx_words, arena.fields[field_idx as usize]) as u64;
                Ok(FixedHandle {
                    space: Some(0),
                    size: 0,
                    offset_space: None,
                    offset_offset: v,
                    ..FixedHandle::default()
                })
            }
            SymbolKind::ValueMap { expr, values } => {
                let idx = self.eval_expr(expr, node_idx, depth + 1)? as usize;
                let v = values
                    .slice(&arena.value_maps)
                    .get(idx)
                    .copied()
                    .unwrap_or(0) as u64;
                Ok(FixedHandle {
                    space: Some(0),
                    size: 0,
                    offset_space: None,
                    offset_offset: v,
                    ..FixedHandle::default()
                })
            }
            SymbolKind::Name { expr, .. } => {
                let v = self.eval_expr(expr, node_idx, depth + 1)? as u64;
                Ok(FixedHandle {
                    space: Some(0),
                    size: 0,
                    offset_space: None,
                    offset_offset: v,
                    ..FixedHandle::default()
                })
            }
            SymbolKind::VarList { expr, varnode_ids } => {
                let idx = self.eval_expr(expr, node_idx, depth + 1)? as usize;
                let Some(vid) = varnode_ids
                    .slice(&arena.var_lists)
                    .get(idx)
                    .copied()
                    .filter(|&id| id != NONE_U32)
                else {
                    return Err(SleighError::NoMatch {
                        addr: self.addr,
                        available: self.bytes.len(),
                    });
                };
                self.resolve_leaf_handle(vid, node_idx, depth + 1)
            }
            SymbolKind::Start => Ok(FixedHandle {
                space: Some(default_sp),
                size: self
                    .spec
                    .raw_space(default_sp)
                    .map_or(8, |s| u32::from(s.addr_bytes)),
                offset_offset: self.inst_start.wrapping_mul(wordsize),
                ..FixedHandle::default()
            }),
            SymbolKind::End => Ok(FixedHandle {
                space: Some(default_sp),
                size: self
                    .spec
                    .raw_space(default_sp)
                    .map_or(8, |s| u32::from(s.addr_bytes)),
                offset_offset: self.inst_next.wrapping_mul(wordsize),
                ..FixedHandle::default()
            }),
            SymbolKind::Next2 => Ok(FixedHandle {
                space: Some(default_sp),
                size: self
                    .spec
                    .raw_space(default_sp)
                    .map_or(8, |s| u32::from(s.addr_bytes)),
                offset_offset: self.inst_next2.wrapping_mul(wordsize),
                ..FixedHandle::default()
            }),
            SymbolKind::Epsilon => Ok(FixedHandle {
                space: Some(0),
                size: 0,
                offset_offset: 0,
                ..FixedHandle::default()
            }),
            SymbolKind::Operand(op) => {
                if op.subsym_id != NONE_U32 {
                    self.resolve_leaf_handle(op.subsym_id, node_idx, depth + 1)
                } else if op.def_expr != NONE_U32 {
                    let v = self.eval_expr(op.def_expr, node_idx, depth + 1)? as u64;
                    Ok(FixedHandle {
                        space: Some(0),
                        size: 0,
                        offset_offset: v,
                        ..FixedHandle::default()
                    })
                } else {
                    Ok(FixedHandle::default())
                }
            }
            _ => Ok(FixedHandle::default()),
        }
    }

    fn collect_context_effects(&mut self) -> Result<Vec<RawContextEffect>, SleighError> {
        let commits = self.commits.clone();
        let mut effects = Vec::with_capacity(commits.len());
        let wordsize = self
            .spec
            .raw_space(self.spec.default_space_raw)
            .map_or(1, |s| u64::from(s.wordsize.max(1)));
        for commit in commits {
            let w = commit.word_idx as usize;
            if w >= 4 {
                continue;
            }
            let op_pos = self.ctor_of(commit.node_idx).and_then(|c| {
                c.operands
                    .slice(&self.spec.arena.operands)
                    .iter()
                    .position(|&id| id == commit.sym_id)
            });
            let hand = if let Some(idx) = op_pos {
                self.ensure_child_handle(commit.node_idx, idx as u32, 0)?
            } else {
                self.resolve_leaf_handle(commit.sym_id, commit.node_idx, 0)?
            };
            let target_offset = if hand.space == Some(self.spec.default_space_raw) {
                hand.offset_offset
            } else {
                hand.offset_offset.wrapping_mul(wordsize)
            };
            let (mask_state, val_state) = ghidra_word_to_ctx_state(w, commit.mask, commit.val_word);
            effects.push(RawContextEffect {
                target_offset,
                mask: mask_state,
                value: val_state,
            });
        }
        Ok(effects)
    }
}

/// Decode one instruction at `addr` from `bytes` under `ctx` using a parsed [`SlaSpec`],
/// optionally accelerating root dispatch with `root_lut` and skipping display formatting
/// when `exec_only` is `true`.
fn collect_tree_ctors(tree: &ParseTree<'_>, out: &mut Vec<CtorKey>) {
    for node in &tree.nodes {
        if let NodeKind::Subtable {
            table_id, ctor_idx, ..
        } = node.kind
        {
            out.push(CtorKey { table_id, ctor_idx });
        }
    }
}

pub(crate) fn matched_constructors_with_lut(
    spec: &SlaSpec,
    root_lut: Option<&RootLut16Table>,
    addr: Address,
    bytes: &[u8],
    ctx: ContextState,
) -> Option<Vec<CtorKey>> {
    let ctx_words = ctx_state_to_ghidra_words(ctx);
    let tree = match ParseTree::resolve(spec, root_lut, addr, 0, bytes, ctx_words) {
        Ok(t) => t,
        Err(_err) => return None,
    };
    let mut out = Vec::new();
    collect_tree_ctors(&tree, &mut out);
    let root_len = tree.nodes[tree.root_idx].length;
    let req_delay = tree
        .ctor_of(tree.root_idx)
        .filter(|c| c.main_tpl != NONE_U32)
        .map_or(0, |c| {
            spec.arena.construct_tpls[c.main_tpl as usize].delay_slot as usize
        });
    let mut delay_bytes = 0usize;
    let mut cur_off = root_len;
    while delay_bytes < req_delay {
        let daddr = Address {
            space: addr.space,
            offset: addr.offset.wrapping_add(cur_off as u64),
        };
        let dtree = match ParseTree::resolve(spec, root_lut, daddr, cur_off, bytes, ctx_words) {
            Ok(t) => t,
            Err(_err) => return None,
        };
        let dlen = dtree.nodes[dtree.root_idx].length;
        collect_tree_ctors(&dtree, &mut out);
        delay_bytes = delay_bytes.checked_add(dlen)?;
        cur_off = cur_off.checked_add(dlen)?;
    }
    Some(out)
}

pub(crate) fn decode_instruction_with_lut(
    spec: &SlaSpec,
    root_lut: Option<&RootLut16Table>,
    addr: Address,
    bytes: &[u8],
    ctx: ContextState,
    exec_only: bool,
) -> Result<RawDecoded, SleighError> {
    let ctx_words = ctx_state_to_ghidra_words(ctx);
    let mut tree = ParseTree::resolve(spec, root_lut, addr, 0, bytes, ctx_words)?;
    let root_len = tree.nodes[tree.root_idx].length;
    let len = u8::try_from(root_len).map_err(|_err| SleighError::InvariantViolation {
        addr,
        detail: format!("decoded length {root_len} exceeds u8"),
    })?;

    let req_delay = tree
        .ctor_of(tree.root_idx)
        .filter(|c| c.main_tpl != NONE_U32)
        .map_or(0, |c| {
            spec.arena.construct_tpls[c.main_tpl as usize].delay_slot as usize
        });

    let mut delay_trees = Vec::new();
    let mut delay_bytes = 0usize;
    if req_delay > 0 {
        let mut cur_off = root_len;
        while delay_bytes < req_delay {
            let daddr = Address {
                space: addr.space,
                offset: addr.offset.wrapping_add(cur_off as u64),
            };
            let dtree = ParseTree::resolve(spec, root_lut, daddr, cur_off, bytes, ctx_words)
                .map_err(|err| SleighError::IncompleteDelaySlot {
                    addr,
                    detail: err.to_string(),
                })?;
            let dlen = dtree.nodes[dtree.root_idx].length;
            delay_bytes =
                delay_bytes
                    .checked_add(dlen)
                    .ok_or_else(|| SleighError::InvariantViolation {
                        addr,
                        detail: "delay slot length overflow".to_string(),
                    })?;
            cur_off = cur_off
                .checked_add(dlen)
                .ok_or_else(|| SleighError::InvariantViolation {
                    addr,
                    detail: "delay slot offset overflow".to_string(),
                })?;
            delay_trees.push(dtree);
        }
        let wordsize = spec
            .raw_space(spec.default_space_raw)
            .map_or(1, |s| u64::from(s.wordsize.max(1)));
        tree.inst_next2 = tree.inst_next.wrapping_add((delay_bytes as u64) / wordsize);
    }

    let delay_slot_bytes =
        u8::try_from(delay_bytes).map_err(|_err| SleighError::InvariantViolation {
            addr,
            detail: format!("delay slot length {delay_bytes} exceeds u8"),
        })?;

    let (mnemonic, operands_text) = if exec_only {
        (String::new(), String::new())
    } else {
        tree.format_display()?
    };
    let ops = tree.emit_pcode(&mut delay_trees)?;
    let context_effects = tree.collect_context_effects()?;

    Ok(RawDecoded {
        len,
        delay_slot_bytes,
        mnemonic,
        operands_text,
        ops,
        context_effects,
    })
}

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

fn ghidra_word_to_ctx_state(word_idx: usize, mask: u32, val: u32) -> (ContextState, ContextState) {
    let mut m_bytes = [0u8; MAX_CONTEXT_BYTES];
    let mut v_bytes = [0u8; MAX_CONTEXT_BYTES];
    let mb = mask.to_be_bytes();
    let vb = val.to_be_bytes();
    let base = word_idx * 4;
    for i in 0..4 {
        m_bytes[base + i] = mb[i].reverse_bits();
        v_bytes[base + i] = vb[i].reverse_bits();
    }
    let m_state = ContextState::from_bytes(&m_bytes).unwrap_or(ContextState::ZERO);
    let v_state = ContextState::from_bytes(&v_bytes).unwrap_or(ContextState::ZERO);
    (m_state, v_state)
}

#[inline]
pub(super) fn match_decision_node(
    arena: &SlaArena,
    mut cur: u32,
    ctx_words: &[u32; 4],
    bytes: &[u8],
    offset: usize,
) -> Option<u32> {
    loop {
        let node = arena.decisions.get(cur as usize)?;
        if node.size == 0 {
            for pair in node.pairs.slice(&arena.pat_pairs) {
                if match_pat_pair(arena, *pair, ctx_words, bytes, offset) {
                    return Some(pair.ctor_idx);
                }
            }
            return None;
        }
        let idx = if node.context_decision {
            extract_be_bits_ctx(ctx_words, node.start_bit, node.size) as usize
        } else {
            extract_be_bits_inst(bytes, offset, node.start_bit, node.size)? as usize
        };
        cur = *node.children.slice(&arena.decision_children).get(idx)?;
    }
}

#[inline]
fn match_pat_pair(
    arena: &SlaArena,
    pair: PatPair,
    ctx_words: &[u32; 4],
    bytes: &[u8],
    offset: usize,
) -> bool {
    if pair.ctx != NONE_U32
        && !match_pat_block_ctx(
            &arena.pat_blocks[pair.ctx as usize],
            &arena.mask_words,
            ctx_words,
        )
    {
        return false;
    }
    if pair.inst != NONE_U32
        && !match_pat_block_inst(
            &arena.pat_blocks[pair.inst as usize],
            &arena.mask_words,
            bytes,
            offset,
        )
    {
        return false;
    }
    true
}

pub(super) fn extract_be_bits_ctx(words: &[u32; 4], start_bit: u32, size: u32) -> u32 {
    if size == 0 || size > 32 || start_bit >= (MAX_CONTEXT_BYTES as u32) * 8 {
        return 0;
    }
    let val = (u128::from(words[0]) << 96)
        | (u128::from(words[1]) << 64)
        | (u128::from(words[2]) << 32)
        | u128::from(words[3]);
    let end = start_bit.saturating_add(size);
    let shifted = if end <= 128 {
        val >> (128 - end)
    } else {
        let over = end - 128;
        if over >= 128 { 0 } else { val << over }
    };
    let mask = if size == 32 {
        u32::MAX
    } else {
        (1u32 << size) - 1
    };
    (shifted as u32) & mask
}

pub(super) fn extract_be_bits_inst(
    bytes: &[u8],
    base_off: usize,
    start_bit: u32,
    size: u32,
) -> Option<u32> {
    if size == 0 {
        return Some(0);
    }
    if size > 32 {
        return None;
    }
    let last_bit = start_bit.checked_add(size - 1)?;
    let first_byte = base_off.checked_add((start_bit / 8) as usize)?;
    let last_byte = base_off.checked_add((last_bit / 8) as usize)?;
    if last_byte >= bytes.len() {
        return None;
    }
    let mut acc = 0u64;
    for &b in &bytes[first_byte..=last_byte] {
        acc = (acc << 8) | u64::from(b);
    }
    let trail_bits = 7 - (last_bit % 8);
    let mask = if size == 32 {
        u64::from(u32::MAX)
    } else {
        (1u64 << size) - 1
    };
    Some(((acc >> trail_bits) & mask) as u32)
}

fn match_pat_block_ctx(pb: &PatBlock, mask_pool: &[MaskWord], words: &[u32; 4]) -> bool {
    if pb.nonzero == 0 {
        return true;
    }
    let mut bytes = [0u8; MAX_CONTEXT_BYTES];
    for (w, &word) in words.iter().enumerate() {
        bytes[w * 4..w * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    for (i, mw) in pb.masks.slice(mask_pool).iter().enumerate() {
        let mask = mw.mask;
        let val = mw.val;
        if mask == 0 {
            continue;
        }
        let Some(off) = i
            .checked_mul(4)
            .and_then(|d| (pb.offset as usize).checked_add(d))
        else {
            return false;
        };
        let mut w = 0u32;
        for b in 0..4 {
            let byte = off
                .checked_add(b)
                .and_then(|pos| bytes.get(pos).copied())
                .unwrap_or(0);
            w = (w << 8) | u32::from(byte);
        }
        if (w & mask) != val {
            return false;
        }
    }
    true
}

fn match_pat_block_inst(
    pb: &PatBlock,
    mask_pool: &[MaskWord],
    bytes: &[u8],
    base_off: usize,
) -> bool {
    if pb.nonzero == 0 {
        return true;
    }
    for (i, mw) in pb.masks.slice(mask_pool).iter().enumerate() {
        let mask = mw.mask;
        let val = mw.val;
        if mask == 0 {
            continue;
        }
        let Some(off) = i
            .checked_mul(4)
            .and_then(|d| (pb.offset as usize).checked_add(d))
            .and_then(|d| base_off.checked_add(d))
        else {
            return false;
        };
        let mut w = 0u32;
        for b in 0..4 {
            let byte_mask = (mask >> (24 - b * 8)) & 0xff;
            let pos = off.checked_add(b);
            if byte_mask != 0 && pos.is_none_or(|p| p >= bytes.len()) {
                return false;
            }
            let byte = pos.and_then(|p| bytes.get(p).copied()).unwrap_or(0);
            w = (w << 8) | u32::from(byte);
        }
        if (w & mask) != val {
            return false;
        }
    }
    true
}

fn read_token_field(bytes: &[u8], base_off: usize, fs: FieldSpec) -> Option<i64> {
    let start = base_off.checked_add(fs.start_byte as usize)?;
    let end = base_off.checked_add(fs.end_byte as usize)?;
    if end < start || end >= bytes.len() {
        return None;
    }
    let mut acc = 0u128;
    if fs.big_endian {
        for &b in &bytes[start..=end] {
            acc = (acc << 8) | u128::from(b);
        }
    } else {
        for &b in bytes[start..=end].iter().rev() {
            acc = (acc << 8) | u128::from(b);
        }
    }
    if fs.shift < 128 {
        acc >>= fs.shift;
    } else {
        acc = 0;
    }
    let width = fs.end_bit.saturating_sub(fs.start_bit).saturating_add(1);
    let val = if width >= 64 {
        acc as u64
    } else {
        (acc as u64) & ((1u64 << width) - 1)
    };
    Some(if fs.sign_bit && width > 0 && width < 64 {
        let shift = 64 - width;
        ((val << shift) as i64) >> shift
    } else {
        val as i64
    })
}

pub(super) fn read_context_field(words: &[u32; 4], fs: FieldSpec) -> i64 {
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
    if fs.shift < 128 {
        acc >>= fs.shift;
    } else {
        acc = 0;
    }
    let width = fs.end_bit.saturating_sub(fs.start_bit).saturating_add(1);
    let val = if width >= 64 {
        acc as u64
    } else {
        (acc as u64) & ((1u64 << width) - 1)
    };
    if fs.sign_bit && width > 0 && width < 64 {
        let shift = 64 - width;
        ((val << shift) as i64) >> shift
    } else {
        val as i64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_context_field_and_extract_bits_bound_huge_ranges() {
        let words = [0x1122_3344, 0x5566_7788, 0x99aa_bbcc, 0xddee_ff00];
        let huge = FieldSpec {
            start_bit: 0,
            end_bit: u32::MAX,
            start_byte: 0,
            end_byte: u32::MAX,
            shift: 0,
            sign_bit: false,
            big_endian: true,
        };
        assert_eq!(read_context_field(&words, huge), 0);
        let past_end = FieldSpec {
            start_byte: 16,
            end_byte: u32::MAX,
            ..huge
        };
        assert_eq!(read_context_field(&words, past_end), 0);
        assert_eq!(extract_be_bits_ctx(&words, u32::MAX, 32), 0);
        assert_eq!(extract_be_bits_ctx(&words, 0, u32::MAX), 0);
        assert_eq!(extract_be_bits_inst(&[0xaa, 0xbb], 0, u32::MAX, 8), None);
        assert_eq!(extract_be_bits_inst(&[0xaa, 0xbb], 0, 0, 33), None);
        let pool = [MaskWord {
            mask: 0xffff_ffff,
            val: 0,
        }];
        let overflow_pb = PatBlock {
            offset: u32::MAX,
            nonzero: 1,
            masks: crate::sla_v4::arena::Span { start: 0, len: 1 },
        };
        assert!(!match_pat_block_inst(
            &overflow_pb,
            &pool,
            &[0u8; 8],
            usize::MAX
        ));
    }
}

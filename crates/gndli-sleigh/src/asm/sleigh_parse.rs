//! Bounded, memoized inverse-grammar parser for [`super::SleighAssembler`].
//!
//! Matches a single `(mnemonic, operands)` pair against a [`SleighAsmIndex`],
//! producing candidate [`AsmNode`] trees binding every operand slot to either a
//! child subtable constructor, a numeric literal, a leaf identifier/name, or an
//! empty placeholder.

use std::collections::BTreeSet;

use crate::hash::{ByteConstraint, PatternClause};
use crate::sla_v4::arena::NONE_U32;
use crate::sla_v4::model::{SlaSpec, SymbolKind};

use super::sleigh_index::{
    AsmTok, BodyPiece, MnemPiece, SleighAsmIndex, SubtableIndex, tokenize_operands,
};

/// Maximum depth of wildcard/prefix subtable chains in mnemonic position.
pub(crate) const MAX_PREFIX_DEPTH: usize = 4;

/// Maximum total parser states explored for a single instruction statement.
pub(crate) const MAX_PARSE_NODES: usize = 4_096;

/// Maximum recursive subtable nesting depth during parsing.
pub(crate) const MAX_DEPTH: usize = 32;

/// Maximum number of complete candidate parse trees returned per statement.
pub(crate) const MAX_PARSE_RESULTS: usize = 64;

const MAX_MNEM_CHAINS: usize = 512;
const MAX_SUB_MATCHES: usize = 16;

/// Resolved child binding for one operand slot of an [`AsmNode`].
#[derive(Clone, Debug)]
pub(super) enum AsmChild {
    /// Child subtable constructor index into the flat arena of an [`AsmTree`].
    Node(usize),
    /// Parsed signed integer literal for `Value`, `ValueMap`, `Context`, or `def_expr`.
    Imm(i64),
    /// Lowercase identifier for `VarList`, `Name`, or `Varnode`.
    Name(String),
    /// Empty / implicit operand (`Epsilon`, `Start`, `End`, `Next2`, or unprinted operand).
    Empty,
}

/// One matched subtable constructor inside an [`AsmTree`].
#[derive(Clone, Debug)]
pub(super) struct AsmNode {
    pub(super) table_id: u32,
    pub(super) ctor_idx: u32,
    pub(super) children: Vec<AsmChild>,
}

/// Flat arena of matched constructor nodes rooted at `root`.
#[derive(Clone, Debug)]
pub(super) struct AsmTree {
    pub(super) nodes: Vec<AsmNode>,
    pub(super) root: usize,
}

impl AsmTree {
    fn new() -> Self {
        Self {
            nodes: Vec::with_capacity(8),
            root: 0,
        }
    }

    fn alloc_node(&mut self, table_id: u32, ctor_idx: u32, num_ops: usize) -> usize {
        let idx = self.nodes.len();
        self.nodes.push(AsmNode {
            table_id,
            ctor_idx,
            children: vec![AsmChild::Empty; num_ops],
        });
        idx
    }
}

/// Deferred body piece contributed by a constructor matched during mnemonic parsing.
#[derive(Clone, Debug)]
struct DeferredBody {
    node_idx: usize,
    table_id: u32,
    piece: BodyPiece,
    ctx_clean: bool,
}

/// Intermediate result after matching the full mnemonic string.
#[derive(Clone, Debug)]
struct MnemMatch {
    tree: AsmTree,
    body: Vec<DeferredBody>,
    wildcard_count: usize,
}

/// Parse one assembly statement `(mnem_lower, raw_ops)` into bounded candidate [`AsmTree`]s.
pub(super) fn parse_statement(
    spec: &SlaSpec,
    index: &SleighAsmIndex,
    ctx_words: &[u32; 4],
    mnem_lower: &str,
    raw_ops: &str,
) -> Vec<AsmTree> {
    let op_toks = tokenize_operands(raw_ops);
    let mut parser = Parser {
        spec,
        index,
        ctx_words,
        mnem: mnem_lower,
        toks: &op_toks,
        nodes_visited: 0,
        active_mnem: BTreeSet::new(),
        failed_body: BTreeSet::new(),
    };

    let mut mnem_matches = Vec::new();
    parser.match_root_mnemonic(&mut mnem_matches);
    mnem_matches.sort_by_key(|m| (m.wildcard_count, m.body.len(), m.tree.nodes.len()));

    // Reserve independent parse budgets for direct (non-wildcard) vs prefix-wrapped matches
    // so dozens of non-prefix x86 variants (e.g. MOV cr/dr/seg/rm64) never starve REX.W.
    let mut results = Vec::new();
    let mut wild_results = Vec::new();
    let base_visited = parser.nodes_visited;
    for mut mm in mnem_matches {
        let is_wild = mm.wildcard_count > 0;
        let target_vec = if is_wild {
            &mut wild_results
        } else {
            &mut results
        };
        if target_vec.len() >= MAX_PARSE_RESULTS {
            continue;
        }
        if !is_wild && parser.nodes_visited.saturating_sub(base_visited) >= MAX_PARSE_NODES / 2 {
            continue;
        }
        if parser.nodes_visited >= MAX_PARSE_NODES {
            break;
        }
        let body = mm.body;
        parser.match_body_seq(&body, 0, 0, &mut mm.tree, 0, target_vec);
    }
    for t in wild_results {
        if results.len() >= MAX_PARSE_RESULTS * 2 {
            break;
        }
        results.push(t);
    }
    results
}

struct Parser<'a> {
    spec: &'a SlaSpec,
    index: &'a SleighAsmIndex,
    ctx_words: &'a [u32; 4],
    mnem: &'a str,
    toks: &'a [AsmTok],
    nodes_visited: usize,
    active_mnem: BTreeSet<(u32, usize, bool)>,
    failed_body: BTreeSet<(u32, usize, bool)>,
}

impl<'a> Parser<'a> {
    fn bump(&mut self) -> bool {
        if self.nodes_visited >= MAX_PARSE_NODES {
            return false;
        }
        self.nodes_visited += 1;
        true
    }

    fn ctor_op_count(&self, table_id: u32, ctor_idx: u32) -> usize {
        let Some(SymbolKind::Subtable { constructors, .. }) =
            self.spec.symbols.get(table_id as usize).map(|s| s.kind)
        else {
            return 0;
        };
        constructors
            .slice(&self.spec.arena.constructors)
            .get(ctor_idx as usize)
            .map_or(0, |c| c.operands.len())
    }

    fn ctor_has_ctx_ops(&self, table_id: u32, ctor_idx: u32) -> bool {
        let Some(SymbolKind::Subtable { constructors, .. }) =
            self.spec.symbols.get(table_id as usize).map(|s| s.kind)
        else {
            return false;
        };
        constructors
            .slice(&self.spec.arena.constructors)
            .get(ctor_idx as usize)
            .is_some_and(|c| c.context_changes.len > 0)
    }

    fn operand_subsym(&self, table_id: u32, ctor_idx: u32, op_idx: u32) -> Option<u32> {
        let SymbolKind::Subtable { constructors, .. } =
            self.spec.symbols.get(table_id as usize)?.kind
        else {
            return None;
        };
        let ctor = constructors
            .slice(&self.spec.arena.constructors)
            .get(ctor_idx as usize)?;
        let &op_sym_id = ctor
            .operands
            .slice(&self.spec.arena.operands)
            .get(op_idx as usize)?;
        let SymbolKind::Operand(op) = self.spec.symbols.get(op_sym_id as usize)?.kind else {
            return None;
        };
        Some(op.subsym_id)
    }

    fn match_root_mnemonic(&mut self, out: &mut Vec<MnemMatch>) {
        let root_tid = self.index.root_table_id;
        let mut tree = AsmTree::new();
        let mut body = Vec::new();
        let mut completed = Vec::new();
        for max_pfx in [0usize, 1, 2, MAX_PREFIX_DEPTH] {
            if out.len() >= MAX_MNEM_CHAINS || self.nodes_visited >= MAX_PARSE_NODES {
                break;
            }
            let prev_len = out.len();
            completed.clear();
            self.match_mnem_subtable(
                MnemSubCtx {
                    table_id: root_tid,
                    pos: 0,
                    ctx_clean: true,
                    depth: 0,
                    prefix_depth: 0,
                    max_prefix: max_pfx,
                },
                &mut tree,
                &mut body,
                &mut completed,
            );
            for mut entry in completed.drain(..) {
                if entry.end_pos == self.mnem.len() {
                    entry.tree.root = entry.node_idx;
                    out.push(MnemMatch {
                        tree: entry.tree,
                        body: entry.body,
                        wildcard_count: entry.wildcard_count,
                    });
                    if out.len() >= MAX_MNEM_CHAINS {
                        break;
                    }
                }
            }
            // Only stop early once depth 1 yielded wildcard matches (skipping depth 2+).
            if max_pfx >= 1 && out.len() > prev_len {
                break;
            }
        }
    }

    fn candidate_mnem_ctors(
        &self,
        table_id: u32,
        st: &'a SubtableIndex,
        rem: &str,
        allow_wildcard: bool,
    ) -> Vec<(u32, bool)> {
        let mut cands = Vec::new();
        if let Some(exact) = st.by_mnem_exact.get(rem) {
            for &c in exact {
                cands.push((c, false));
            }
        }
        for (idx, _) in rem.char_indices().skip(1) {
            if let Some(list) = st.by_mnem_prefix.get(&rem[..idx]) {
                for &c in list {
                    cands.push((c, false));
                }
            }
        }
        if !rem.is_empty()
            && let Some(list) = st.by_mnem_prefix.get(rem)
        {
            for &c in list {
                cands.push((c, false));
            }
        }
        if allow_wildcard {
            // Order wildcards so:
            //   0 = pure context/phase wrappers (0 inst bytes),
            //   1 = REX-style 1-byte prefixes whose context actions update opsize/rex (not segment overrides),
            //   2 = other 1-byte prefixes (segment/lock/rep/66/67),
            //   3+ = multi-byte prefixes (VEX/EVEX).
            let mut wilds: Vec<(usize, u32)> = st
                .mnem_wildcards
                .iter()
                .map(|&c| {
                    let is_phase = st
                        .ctors
                        .get(c as usize)
                        .is_some_and(|t| t.mnem_pieces.len() == 1 && t.body_pieces.is_empty());
                    let min_inst = st
                        .ctors
                        .get(c as usize)
                        .and_then(|t| t.patterns.iter().map(|p| p.inst.len()).min())
                        .unwrap_or(usize::MAX);
                    let ctx_op_count = self
                        .spec
                        .symbols
                        .get(table_id as usize)
                        .and_then(|sym| match sym.kind {
                            SymbolKind::Subtable { constructors, .. } => constructors
                                .slice(&self.spec.arena.constructors)
                                .get(c as usize)
                                .map(|ct| ct.context_changes.len()),
                            _ => None,
                        })
                        .unwrap_or(0);
                    let rank = if is_phase && min_inst == 0 {
                        0
                    } else if is_phase && min_inst == 1 && ctx_op_count >= 4 {
                        // Prefer rich mode-setting prefixes (e.g. x86 REX) over 1-op segment overrides.
                        1
                    } else if is_phase && min_inst == 1 {
                        2
                    } else {
                        3 + min_inst.min(16)
                    };
                    (rank, c)
                })
                .collect();
            wilds.sort();
            for (_rank, c) in wilds {
                cands.push((c, true));
            }
        } else {
            for &c in &st.mnem_wildcards {
                if st
                    .ctors
                    .get(c as usize)
                    .is_some_and(|t| t.mnem_pieces.is_empty())
                {
                    cands.push((c, false));
                }
            }
        }
        cands
    }

    fn match_mnem_subtable(
        &mut self,
        sc: MnemSubCtx,
        tree: &mut AsmTree,
        body: &mut Vec<DeferredBody>,
        out: &mut Vec<MnemSubResult>,
    ) {
        if sc.depth >= MAX_DEPTH || out.len() >= MAX_MNEM_CHAINS || !self.bump() {
            return;
        }
        let guard = (sc.table_id, sc.pos, sc.ctx_clean);
        if sc.ctx_clean && !self.active_mnem.insert(guard) {
            return;
        }
        let Some(st) = self.index.subtables.get(&sc.table_id) else {
            if sc.ctx_clean {
                let _rm = self.active_mnem.remove(&guard);
            }
            return;
        };
        let rem = &self.mnem[sc.pos..];
        let cands =
            self.candidate_mnem_ctors(sc.table_id, st, rem, sc.prefix_depth < sc.max_prefix);
        for (cidx, is_wild) in cands {
            if out.len() >= MAX_MNEM_CHAINS || self.nodes_visited >= MAX_PARSE_NODES {
                break;
            }
            let Some(tmpl) = st.ctors.get(cidx as usize) else {
                continue;
            };
            if sc.ctx_clean && !ctx_compatible(&tmpl.patterns, self.ctx_words) {
                continue;
            }
            // In iterative-deepening pass `max_prefix > 0`, skip non-wildcards at depth 0
            // (already collected by the `max_prefix == 0` pass).
            if sc.depth == 0 && sc.max_prefix > 0 && !is_wild {
                continue;
            }
            let has_ctx_ops = self.ctor_has_ctx_ops(sc.table_id, cidx);
            let child_ctx_clean = sc.ctx_clean && !has_ctx_ops;
            if !sc.ctx_clean && is_wild && !has_ctx_ops && tmpl.mnem_pieces.len() == 1 {
                continue;
            }
            let saved_nodes = tree.nodes.len();
            let saved_body = body.len();
            let node_idx =
                tree.alloc_node(sc.table_id, cidx, self.ctor_op_count(sc.table_id, cidx));
            let next_pfx = if is_wild {
                sc.prefix_depth + 1
            } else {
                sc.prefix_depth
            };
            let mut piece_results = Vec::new();
            self.match_mnem_pieces(
                &tmpl.mnem_pieces,
                0,
                MnemPieceCtx {
                    node_idx,
                    table_id: sc.table_id,
                    ctor_idx: cidx,
                    pos: sc.pos,
                    ctx_clean: child_ctx_clean,
                    depth: sc.depth + 1,
                    prefix_depth: next_pfx,
                    max_prefix: sc.max_prefix,
                    wildcard_count: usize::from(is_wild),
                },
                tree,
                body,
                &mut piece_results,
            );
            for mut pr in piece_results {
                for bp in &tmpl.body_pieces {
                    pr.body.push(DeferredBody {
                        node_idx,
                        table_id: sc.table_id,
                        piece: bp.clone(),
                        ctx_clean: child_ctx_clean,
                    });
                }
                out.push(pr);
                if out.len() >= MAX_MNEM_CHAINS {
                    break;
                }
            }
            tree.nodes.truncate(saved_nodes);
            body.truncate(saved_body);
        }
        if sc.ctx_clean {
            let _rm = self.active_mnem.remove(&guard);
        }
    }

    fn match_mnem_pieces(
        &mut self,
        pieces: &[MnemPiece],
        pidx: usize,
        ctx: MnemPieceCtx,
        tree: &mut AsmTree,
        body: &mut Vec<DeferredBody>,
        out: &mut Vec<MnemSubResult>,
    ) {
        if out.len() >= MAX_MNEM_CHAINS || !self.bump() {
            return;
        }
        if pidx >= pieces.len() {
            out.push(MnemSubResult {
                node_idx: ctx.node_idx,
                end_pos: ctx.pos,
                tree: tree.clone(),
                body: body.clone(),
                wildcard_count: ctx.wildcard_count,
            });
            return;
        }
        match &pieces[pidx] {
            MnemPiece::Lit(lit) => {
                if self.mnem[ctx.pos..].starts_with(lit.as_str()) {
                    let next = MnemPieceCtx {
                        pos: ctx.pos + lit.len(),
                        ..ctx
                    };
                    self.match_mnem_pieces(pieces, pidx + 1, next, tree, body, out);
                }
            }
            MnemPiece::Operand(op_idx) => {
                let Some(subsym_id) = self.operand_subsym(ctx.table_id, ctx.ctor_idx, *op_idx)
                else {
                    return;
                };
                if subsym_id == NONE_U32 {
                    self.match_mnem_pieces(pieces, pidx + 1, ctx, tree, body, out);
                    return;
                }
                match self.spec.symbols.get(subsym_id as usize).map(|s| s.kind) {
                    Some(SymbolKind::Subtable { .. }) => {
                        let mut sub_res = Vec::new();
                        self.match_mnem_subtable(
                            MnemSubCtx {
                                table_id: subsym_id,
                                pos: ctx.pos,
                                ctx_clean: ctx.ctx_clean,
                                depth: ctx.depth,
                                prefix_depth: ctx.prefix_depth,
                                max_prefix: ctx.max_prefix,
                            },
                            tree,
                            body,
                            &mut sub_res,
                        );
                        for mut sr in sub_res {
                            if let Some(slot) = sr.tree.nodes[ctx.node_idx]
                                .children
                                .get_mut(*op_idx as usize)
                            {
                                *slot = AsmChild::Node(sr.node_idx);
                            }
                            let next_ctx = MnemPieceCtx {
                                pos: sr.end_pos,
                                wildcard_count: ctx.wildcard_count + sr.wildcard_count,
                                ..ctx
                            };
                            self.match_mnem_pieces(
                                pieces,
                                pidx + 1,
                                next_ctx,
                                &mut sr.tree,
                                &mut sr.body,
                                out,
                            );
                        }
                    }
                    Some(SymbolKind::Name { .. } | SymbolKind::VarList { .. }) => {
                        let rem = &self.mnem[ctx.pos..];
                        let map = self
                            .index
                            .name_maps
                            .get(&subsym_id)
                            .or_else(|| self.index.var_lists.get(&subsym_id));
                        if let Some(rev) = map {
                            for key in rev.keys() {
                                if rem.starts_with(key.as_str()) {
                                    let prev =
                                        tree.nodes[ctx.node_idx].children[*op_idx as usize].clone();
                                    tree.nodes[ctx.node_idx].children[*op_idx as usize] =
                                        AsmChild::Name(key.clone());
                                    let next = MnemPieceCtx {
                                        pos: ctx.pos + key.len(),
                                        ..ctx
                                    };
                                    self.match_mnem_pieces(pieces, pidx + 1, next, tree, body, out);
                                    tree.nodes[ctx.node_idx].children[*op_idx as usize] = prev;
                                }
                            }
                        }
                    }
                    Some(SymbolKind::Varnode { .. }) => {
                        let name = self
                            .spec
                            .arena
                            .str(self.spec.symbols[subsym_id as usize].name)
                            .to_ascii_lowercase();
                        if self.mnem[ctx.pos..].starts_with(name.as_str()) {
                            let prev = tree.nodes[ctx.node_idx].children[*op_idx as usize].clone();
                            tree.nodes[ctx.node_idx].children[*op_idx as usize] =
                                AsmChild::Name(name.clone());
                            let next = MnemPieceCtx {
                                pos: ctx.pos + name.len(),
                                ..ctx
                            };
                            self.match_mnem_pieces(pieces, pidx + 1, next, tree, body, out);
                            tree.nodes[ctx.node_idx].children[*op_idx as usize] = prev;
                        }
                    }
                    Some(SymbolKind::Epsilon) => {
                        self.match_mnem_pieces(pieces, pidx + 1, ctx, tree, body, out);
                    }
                    _ => {}
                }
            }
        }
    }

    fn match_body_seq(
        &mut self,
        body: &[DeferredBody],
        bidx: usize,
        tpos: usize,
        tree: &mut AsmTree,
        depth: usize,
        out: &mut Vec<AsmTree>,
    ) {
        if out.len() >= MAX_PARSE_RESULTS || depth >= MAX_DEPTH || !self.bump() {
            return;
        }
        if bidx >= body.len() {
            if tpos == self.toks.len() {
                out.push(tree.clone());
            }
            return;
        }
        let item = &body[bidx];
        match &item.piece {
            BodyPiece::Tok(expected) => {
                if let Some(next_pos) = match_literal_tok(self.toks, tpos, expected) {
                    self.match_body_seq(body, bidx + 1, next_pos, tree, depth, out);
                }
            }
            BodyPiece::Operand(op_idx) => {
                let ctor_idx = tree.nodes[item.node_idx].ctor_idx;
                let matches = self.match_operand(
                    item.table_id,
                    ctor_idx,
                    *op_idx,
                    tpos,
                    item.ctx_clean,
                    depth + 1,
                );
                for m in matches {
                    let saved_len = tree.nodes.len();
                    let child_val = graft_child(tree, m.child);
                    let prev = tree.nodes[item.node_idx].children[*op_idx as usize].clone();
                    tree.nodes[item.node_idx].children[*op_idx as usize] = child_val;
                    self.match_body_seq(body, bidx + 1, m.end_pos, tree, depth, out);
                    tree.nodes[item.node_idx].children[*op_idx as usize] = prev;
                    tree.nodes.truncate(saved_len);
                    if out.len() >= MAX_PARSE_RESULTS {
                        break;
                    }
                }
            }
        }
    }

    fn match_operand(
        &mut self,
        table_id: u32,
        ctor_idx: u32,
        op_idx: u32,
        tpos: usize,
        ctx_clean: bool,
        depth: usize,
    ) -> Vec<OperandMatch> {
        let Some(subsym_id) = self.operand_subsym(table_id, ctor_idx, op_idx) else {
            return Vec::new();
        };
        if subsym_id == NONE_U32 {
            // Bare operand with `def_expr`: match an integer immediate.
            return parse_imm_tok(self.toks, tpos)
                .into_iter()
                .map(|(val, end_pos)| OperandMatch {
                    child: DetachedChild::Imm(val),
                    end_pos,
                })
                .collect();
        }
        let Some(sym) = self.spec.symbols.get(subsym_id as usize) else {
            return Vec::new();
        };
        match sym.kind {
            SymbolKind::Subtable { .. } => {
                self.match_body_subtable(subsym_id, tpos, ctx_clean, depth)
            }
            SymbolKind::Varnode { .. } => {
                let want = self.spec.arena.str(sym.name).trim().to_ascii_lowercase();
                if let Some((got, end_pos)) = parse_ident_tok(self.toks, tpos, true)
                    && got == want
                {
                    return vec![OperandMatch {
                        child: DetachedChild::Name(want),
                        end_pos,
                    }];
                }
                Vec::new()
            }
            SymbolKind::VarList { .. } => {
                let Some(rev) = self.index.var_lists.get(&subsym_id) else {
                    return Vec::new();
                };
                match_name_map(self.toks, tpos, rev, true)
            }
            SymbolKind::Name { .. } => {
                let Some(rev) = self.index.name_maps.get(&subsym_id) else {
                    return Vec::new();
                };
                match_name_map(self.toks, tpos, rev, false)
            }
            SymbolKind::Value { .. }
            | SymbolKind::ValueMap { .. }
            | SymbolKind::Context { .. }
            | SymbolKind::Start
            | SymbolKind::End
            | SymbolKind::Next2 => parse_imm_tok(self.toks, tpos)
                .into_iter()
                .map(|(val, end_pos)| OperandMatch {
                    child: DetachedChild::Imm(val),
                    end_pos,
                })
                .collect(),
            SymbolKind::Epsilon => vec![OperandMatch {
                child: DetachedChild::Empty,
                end_pos: tpos,
            }],
            _ => Vec::new(),
        }
    }

    fn match_body_subtable(
        &mut self,
        table_id: u32,
        tpos: usize,
        ctx_clean: bool,
        depth: usize,
    ) -> Vec<OperandMatch> {
        if depth >= MAX_DEPTH || !self.bump() {
            return Vec::new();
        }
        let fail_key = (table_id, tpos, ctx_clean);
        if self.failed_body.contains(&fail_key) {
            return Vec::new();
        }
        let Some(st) = self.index.subtables.get(&table_id) else {
            return Vec::new();
        };

        let mut cands = Vec::new();
        if let Some((ident, _)) = parse_ident_tok(self.toks, tpos, true)
            && let Some(list) = st.body_by_first_ident.get(&ident)
        {
            cands.extend_from_slice(list);
        }
        cands.extend_from_slice(&st.body_wildcards);

        let mut out = Vec::new();
        for cidx in cands {
            if out.len() >= MAX_SUB_MATCHES || self.nodes_visited >= MAX_PARSE_NODES {
                break;
            }
            let Some(tmpl) = st.ctors.get(cidx as usize) else {
                continue;
            };
            if ctx_clean && !ctx_compatible(&tmpl.patterns, self.ctx_words) {
                continue;
            }
            let child_ctx_clean = ctx_clean && !self.ctor_has_ctx_ops(table_id, cidx);
            let mut sub_tree = AsmTree::new();
            let root = sub_tree.alloc_node(table_id, cidx, self.ctor_op_count(table_id, cidx));
            sub_tree.root = root;
            self.match_template_pieces(
                &tmpl.all_pieces,
                0,
                SubPieceCtx {
                    table_id,
                    ctor_idx: cidx,
                    ctx_clean: child_ctx_clean,
                    depth: depth + 1,
                },
                tpos,
                &mut sub_tree,
                &mut out,
            );
        }
        if out.is_empty() && self.nodes_visited < MAX_PARSE_NODES {
            let _ins = self.failed_body.insert(fail_key);
        }
        out
    }

    fn match_template_pieces(
        &mut self,
        pieces: &[BodyPiece],
        pidx: usize,
        ctx: SubPieceCtx,
        tpos: usize,
        tree: &mut AsmTree,
        out: &mut Vec<OperandMatch>,
    ) {
        if out.len() >= MAX_SUB_MATCHES || !self.bump() {
            return;
        }
        if pidx >= pieces.len() {
            out.push(OperandMatch {
                child: DetachedChild::Tree(tree.clone()),
                end_pos: tpos,
            });
            return;
        }
        match &pieces[pidx] {
            BodyPiece::Tok(expected) => {
                if let Some(next_pos) = match_literal_tok(self.toks, tpos, expected) {
                    self.match_template_pieces(pieces, pidx + 1, ctx, next_pos, tree, out);
                }
            }
            BodyPiece::Operand(op_idx) => {
                let matches = self.match_operand(
                    ctx.table_id,
                    ctx.ctor_idx,
                    *op_idx,
                    tpos,
                    ctx.ctx_clean,
                    ctx.depth,
                );
                let root = tree.root;
                for m in matches {
                    let saved = tree.nodes.len();
                    let cv = graft_child(tree, m.child);
                    let prev = tree.nodes[root].children[*op_idx as usize].clone();
                    tree.nodes[root].children[*op_idx as usize] = cv;
                    self.match_template_pieces(pieces, pidx + 1, ctx, m.end_pos, tree, out);
                    tree.nodes[root].children[*op_idx as usize] = prev;
                    tree.nodes.truncate(saved);
                    if out.len() >= MAX_SUB_MATCHES {
                        break;
                    }
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct MnemSubCtx {
    table_id: u32,
    pos: usize,
    ctx_clean: bool,
    depth: usize,
    prefix_depth: usize,
    max_prefix: usize,
}

#[derive(Clone, Copy)]
struct MnemPieceCtx {
    node_idx: usize,
    table_id: u32,
    ctor_idx: u32,
    pos: usize,
    ctx_clean: bool,
    depth: usize,
    prefix_depth: usize,
    max_prefix: usize,
    wildcard_count: usize,
}

#[derive(Clone, Copy)]
struct SubPieceCtx {
    table_id: u32,
    ctor_idx: u32,
    ctx_clean: bool,
    depth: usize,
}

struct MnemSubResult {
    node_idx: usize,
    end_pos: usize,
    tree: AsmTree,
    body: Vec<DeferredBody>,
    wildcard_count: usize,
}

enum DetachedChild {
    Tree(AsmTree),
    Imm(i64),
    Name(String),
    Empty,
}

struct OperandMatch {
    child: DetachedChild,
    end_pos: usize,
}

fn graft_child(dst: &mut AsmTree, child: DetachedChild) -> AsmChild {
    match child {
        DetachedChild::Empty => AsmChild::Empty,
        DetachedChild::Imm(v) => AsmChild::Imm(v),
        DetachedChild::Name(s) => AsmChild::Name(s),
        DetachedChild::Tree(sub) => {
            let offset = dst.nodes.len();
            for mut node in sub.nodes {
                for ch in &mut node.children {
                    if let AsmChild::Node(idx) = ch {
                        *idx += offset;
                    }
                }
                dst.nodes.push(node);
            }
            AsmChild::Node(sub.root + offset)
        }
    }
}

fn match_literal_tok(toks: &[AsmTok], tpos: usize, expected: &AsmTok) -> Option<usize> {
    if toks.get(tpos) == Some(expected) {
        return Some(tpos + 1);
    }
    // Allow optional `#` immediate prefix in templates (e.g. `#0x10` matching `0x10`).
    if expected == &AsmTok::Punct('#')
        && matches!(toks.get(tpos), Some(AsmTok::Int(_) | AsmTok::Punct('-')))
    {
        return Some(tpos);
    }
    None
}

fn parse_ident_tok(toks: &[AsmTok], tpos: usize, allow_dollar: bool) -> Option<(String, usize)> {
    let mut pos = tpos;
    if allow_dollar && toks.get(pos) == Some(&AsmTok::Punct('$')) {
        pos += 1;
    }
    match toks.get(pos) {
        Some(AsmTok::Ident(s)) => Some((s.clone(), pos + 1)),
        _ => None,
    }
}

fn match_name_map(
    toks: &[AsmTok],
    tpos: usize,
    rev: &std::collections::BTreeMap<String, Vec<i64>>,
    allow_dollar: bool,
) -> Vec<OperandMatch> {
    let mut out = Vec::new();
    if let Some((ident, end_pos)) = parse_ident_tok(toks, tpos, allow_dollar)
        && rev.contains_key(&ident)
    {
        out.push(OperandMatch {
            child: DetachedChild::Name(ident),
            end_pos,
        });
    }
    if rev.contains_key("") {
        out.push(OperandMatch {
            child: DetachedChild::Name(String::new()),
            end_pos: tpos,
        });
    }
    out
}

fn parse_imm_tok(toks: &[AsmTok], tpos: usize) -> Option<(i64, usize)> {
    let mut pos = tpos;
    if toks.get(pos) == Some(&AsmTok::Punct('#')) {
        pos += 1;
    }
    let neg = if toks.get(pos) == Some(&AsmTok::Punct('-')) {
        pos += 1;
        true
    } else if toks.get(pos) == Some(&AsmTok::Punct('+')) {
        pos += 1;
        false
    } else {
        false
    };
    let AsmTok::Int(mag) = *toks.get(pos)? else {
        return None;
    };
    let val = if neg {
        let signed = -mag;
        if signed < i128::from(i64::MIN) {
            return None;
        }
        signed as i64
    } else if mag <= i128::from(u64::MAX) {
        (mag as u64) as i64
    } else {
        return None;
    };
    Some((val, pos + 1))
}

fn ctx_compatible(patterns: &[PatternClause], ctx_words: &[u32; 4]) -> bool {
    if patterns.is_empty() {
        return false;
    }
    patterns
        .iter()
        .any(|clause| check_ctx_constraints(&clause.ctx, ctx_words))
}

/// Verify that every context byte constraint in `constraints` matches `ctx_words`.
pub(super) fn check_ctx_constraints(constraints: &[ByteConstraint], ctx_words: &[u32; 4]) -> bool {
    for c in constraints {
        let w = (c.offset / 4) as usize;
        let b = (c.offset % 4) as usize;
        let byte = ctx_words.get(w).map_or(0, |word| word.to_be_bytes()[b]);
        if (byte & c.mask) != c.val {
            return false;
        }
    }
    true
}

//! Inverse grammar index built lazily over a [`SlaSpec`] for [`super::SleighAssembler`].
//!
//! Inverts each subtable's [`DecisionNode`](crate::sla_v4::model::DecisionNode) into
//! canonical `(ctx, inst)` bit-pattern clauses, compiles constructor display templates
//! into mnemonic and operand pieces, indexes mnemonic-position subtables by exact
//! mnemonic and literal prefix (plus a wildcard list), and builds reverse maps for
//! `VarList`, `Name`, and `ValueMap` leaf symbols.

use std::collections::{BTreeMap, BTreeSet};

use crate::hash::{PatternClause, collect_subtable_patterns};
use crate::sla_v4::arena::{NONE_U32, PrintPieceView};
use crate::sla_v4::model::{Constructor, SlaSpec, SymbolKind};

/// Canonical operand token shared between display templates and input statements.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum AsmTok {
    Ident(String),
    Int(i128),
    Punct(char),
}

/// One piece inside a constructor's display template.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum MnemPiece {
    Lit(String),
    Operand(u32),
}

/// One piece inside a constructor's tokenized operand/body template.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum BodyPiece {
    Tok(AsmTok),
    Operand(u32),
}

/// Compiled display template for a single constructor.
#[derive(Clone, Debug, Default)]
pub(super) struct CtorTemplate {
    pub(super) mnem_pieces: Vec<MnemPiece>,
    pub(super) body_pieces: Vec<BodyPiece>,
    pub(super) all_pieces: Vec<BodyPiece>,
    pub(super) patterns: Vec<PatternClause>,
}

/// Inverted index for a single SLEIGH subtable.
#[derive(Clone, Debug, Default)]
pub(super) struct SubtableIndex {
    pub(super) ctors: Vec<CtorTemplate>,
    pub(super) by_mnem_exact: BTreeMap<String, Vec<u32>>,
    pub(super) by_mnem_prefix: BTreeMap<String, Vec<u32>>,
    pub(super) mnem_wildcards: Vec<u32>,
    pub(super) body_by_first_ident: BTreeMap<String, Vec<u32>>,
    pub(super) body_wildcards: Vec<u32>,
}

/// Complete lazy inverse-assembly index over one [`SlaSpec`].
#[derive(Clone, Debug)]
pub(crate) struct SleighAsmIndex {
    pub(super) root_table_id: u32,
    pub(super) alignment: u32,
    pub(super) max_delay: u32,
    pub(super) default_wordsize: u64,
    pub(super) subtables: BTreeMap<u32, SubtableIndex>,
    pub(super) var_lists: BTreeMap<u32, BTreeMap<String, Vec<i64>>>,
    pub(super) name_maps: BTreeMap<u32, BTreeMap<String, Vec<i64>>>,
    pub(super) value_maps: BTreeMap<u32, BTreeMap<i64, Vec<i64>>>,
}

const RADIX_HEX: u32 = 16;
const RADIX_BIN: u32 = 2;
const RADIX_DEC: u32 = 10;

impl SleighAsmIndex {
    /// Build an inverse-assembly index from `spec` (caller must verify `!exec_only`).
    pub(crate) fn build(spec: &SlaSpec) -> Self {
        let arena = &spec.arena;
        let mut var_lists: BTreeMap<u32, BTreeMap<String, Vec<i64>>> = BTreeMap::new();
        let mut name_maps: BTreeMap<u32, BTreeMap<String, Vec<i64>>> = BTreeMap::new();
        let mut value_maps: BTreeMap<u32, BTreeMap<i64, Vec<i64>>> = BTreeMap::new();

        for (sid, sym) in spec.symbols.iter().enumerate() {
            let sid_u32 = sid as u32;
            match sym.kind {
                SymbolKind::VarList { varnode_ids, .. } => {
                    let mut rev: BTreeMap<String, Vec<i64>> = BTreeMap::new();
                    for (idx, &vid) in varnode_ids.slice(&arena.var_lists).iter().enumerate() {
                        if vid == NONE_U32 {
                            continue;
                        }
                        if let Some(vs) = spec.symbols.get(vid as usize) {
                            let key = arena.str(vs.name).trim().to_ascii_lowercase();
                            rev.entry(key).or_default().push(idx as i64);
                        }
                    }
                    let _prev = var_lists.insert(sid_u32, rev);
                }
                SymbolKind::Name { names, .. } => {
                    let mut rev: BTreeMap<String, Vec<i64>> = BTreeMap::new();
                    for (idx, &span) in names.slice(&arena.name_spans).iter().enumerate() {
                        let key = arena.str(span).trim().to_ascii_lowercase();
                        rev.entry(key).or_default().push(idx as i64);
                    }
                    let _prev = name_maps.insert(sid_u32, rev);
                }
                SymbolKind::ValueMap { values, .. } => {
                    let mut rev: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
                    for (idx, &val) in values.slice(&arena.value_maps).iter().enumerate() {
                        rev.entry(val).or_default().push(idx as i64);
                    }
                    let _prev = value_maps.insert(sid_u32, rev);
                }
                _ => {}
            }
        }

        // Find all subtables reachable from mnemonic position starting at root.
        let mnem_tables = collect_mnem_position_tables(spec);

        let mut visit_stamp = vec![0u32; arena.decisions.len()];
        let mut stamp = 0u32;
        let mut subtables: BTreeMap<u32, SubtableIndex> = BTreeMap::new();

        for (sid, sym) in spec.symbols.iter().enumerate() {
            let SymbolKind::Subtable {
                constructors,
                decision,
            } = sym.kind
            else {
                continue;
            };
            let tid = sid as u32;
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                visit_stamp.fill(0);
                stamp = 1;
            }
            let pat_map = collect_subtable_patterns(arena, decision, &mut visit_stamp, stamp);
            let ctor_slice = constructors.slice(&arena.constructors);
            let is_mnem_table = mnem_tables.contains(&tid);
            let mut st_idx = SubtableIndex {
                ctors: Vec::with_capacity(ctor_slice.len()),
                ..SubtableIndex::default()
            };

            for (cidx, ctor) in ctor_slice.iter().enumerate() {
                let cidx_u32 = cidx as u32;
                let patterns = pat_map.get(&cidx_u32).cloned().unwrap_or_default();
                let tmpl = compile_ctor_template(spec, ctor, patterns);

                if is_mnem_table {
                    index_mnem_ctor(&mut st_idx, cidx_u32, &tmpl);
                }
                index_body_ctor(&mut st_idx, cidx_u32, &tmpl);
                st_idx.ctors.push(tmpl);
            }
            let _prev = subtables.insert(tid, st_idx);
        }

        let default_wordsize = spec
            .raw_space(spec.default_space_raw)
            .map_or(1, |s| u64::from(s.wordsize.max(1)));

        Self {
            root_table_id: spec.root_subtable_id,
            alignment: spec.alignment.max(1),
            max_delay: spec.max_delay,
            default_wordsize,
            subtables,
            var_lists,
            name_maps,
            value_maps,
        }
    }
}

fn collect_mnem_position_tables(spec: &SlaSpec) -> BTreeSet<u32> {
    let mut visited = BTreeSet::new();
    let mut stack = vec![spec.root_subtable_id];
    let arena = &spec.arena;
    while let Some(tid) = stack.pop() {
        if !visited.insert(tid) {
            continue;
        }
        let Some(SymbolKind::Subtable { constructors, .. }) =
            spec.symbols.get(tid as usize).map(|s| s.kind)
        else {
            continue;
        };
        for ctor in constructors.slice(&arena.constructors) {
            let pieces = ctor.print_pieces.slice(&arena.print_pieces);
            let end = if ctor.first_whitespace >= 0 {
                (ctor.first_whitespace as usize).min(pieces.len())
            } else {
                pieces.len()
            };
            let operands = ctor.operands.slice(&arena.operands);
            for piece in &pieces[..end] {
                if let PrintPieceView::Operand(op_idx) = piece.view(&arena.strings)
                    && let Some(&op_sym_id) = operands.get(op_idx as usize)
                    && let Some(SymbolKind::Operand(op)) =
                        spec.symbols.get(op_sym_id as usize).map(|s| s.kind)
                    && op.subsym_id != NONE_U32
                    && matches!(
                        spec.symbols.get(op.subsym_id as usize).map(|s| s.kind),
                        Some(SymbolKind::Subtable { .. })
                    )
                {
                    stack.push(op.subsym_id);
                }
            }
        }
    }
    visited
}

fn compile_ctor_template(
    spec: &SlaSpec,
    ctor: &Constructor,
    patterns: Vec<PatternClause>,
) -> CtorTemplate {
    let arena = &spec.arena;
    let pieces = ctor.print_pieces.slice(&arena.print_pieces);
    let fw_end = if ctor.first_whitespace >= 0 {
        (ctor.first_whitespace as usize).min(pieces.len())
    } else {
        pieces.len()
    };
    let body_start = if ctor.first_whitespace >= 0 {
        (ctor.first_whitespace as usize + 1).min(pieces.len())
    } else {
        pieces.len()
    };

    let mut mnem_pieces = Vec::new();
    for piece in &pieces[..fw_end] {
        match piece.view(&arena.strings) {
            PrintPieceView::Literal(s) => {
                let lower: String = s
                    .chars()
                    .filter(|c| !c.is_ascii_whitespace())
                    .map(|c| c.to_ascii_lowercase())
                    .collect();
                if !lower.is_empty() {
                    if let Some(MnemPiece::Lit(prev)) = mnem_pieces.last_mut() {
                        prev.push_str(&lower);
                    } else {
                        mnem_pieces.push(MnemPiece::Lit(lower));
                    }
                }
            }
            PrintPieceView::Operand(idx) => {
                mnem_pieces.push(MnemPiece::Operand(idx));
            }
        }
    }

    let body_pieces = compile_body_slice(&pieces[body_start..], &arena.strings);
    let all_pieces = compile_body_slice(pieces, &arena.strings);

    CtorTemplate {
        mnem_pieces,
        body_pieces,
        all_pieces,
        patterns,
    }
}

fn compile_body_slice(
    pieces: &[crate::sla_v4::arena::PrintPiece],
    strings: &str,
) -> Vec<BodyPiece> {
    let mut out = Vec::new();
    let mut lit_buf = String::new();
    for piece in pieces {
        match piece.view(strings) {
            PrintPieceView::Literal(s) => lit_buf.push_str(s),
            PrintPieceView::Operand(idx) => {
                if !lit_buf.is_empty() {
                    for tok in tokenize_operands(&lit_buf) {
                        out.push(BodyPiece::Tok(tok));
                    }
                    lit_buf.clear();
                }
                out.push(BodyPiece::Operand(idx));
            }
        }
    }
    if !lit_buf.is_empty() {
        for tok in tokenize_operands(&lit_buf) {
            out.push(BodyPiece::Tok(tok));
        }
    }
    out
}

fn index_mnem_ctor(st: &mut SubtableIndex, cidx: u32, tmpl: &CtorTemplate) {
    if tmpl.patterns.is_empty() {
        return;
    }
    match tmpl.mnem_pieces.as_slice() {
        [MnemPiece::Lit(exact)] => {
            st.by_mnem_exact
                .entry(exact.clone())
                .or_default()
                .push(cidx);
        }
        [MnemPiece::Lit(prefix), ..] => {
            st.by_mnem_prefix
                .entry(prefix.clone())
                .or_default()
                .push(cidx);
        }
        _ => {
            st.mnem_wildcards.push(cidx);
        }
    }
}

fn index_body_ctor(st: &mut SubtableIndex, cidx: u32, tmpl: &CtorTemplate) {
    if tmpl.patterns.is_empty() {
        return;
    }
    match tmpl.all_pieces.first() {
        Some(BodyPiece::Tok(AsmTok::Ident(id))) => {
            st.body_by_first_ident
                .entry(id.clone())
                .or_default()
                .push(cidx);
        }
        _ => {
            st.body_wildcards.push(cidx);
        }
    }
}

/// Tokenize an operand display string or assembly operand text into canonical [`AsmTok`]s.
pub(super) fn tokenize_operands(text: &str) -> Vec<AsmTok> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            out.push(AsmTok::Ident(text[start..i].to_ascii_lowercase()));
            continue;
        }
        if b.is_ascii_digit() {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let raw = &text[start..i];
            if let Some(val) = parse_tok_int(raw) {
                out.push(AsmTok::Int(val));
            } else {
                out.push(AsmTok::Ident(raw.to_ascii_lowercase()));
            }
            continue;
        }
        let ch = text[i..].chars().next().unwrap_or(' ');
        out.push(AsmTok::Punct(ch));
        i += ch.len_utf8();
    }
    out
}

fn parse_tok_int(raw: &str) -> Option<i128> {
    let clean = raw.replace('_', "");
    let res = if let Some(hex) = clean
        .strip_prefix("0x")
        .or_else(|| clean.strip_prefix("0X"))
    {
        u128::from_str_radix(hex, RADIX_HEX)
    } else if let Some(bin) = clean
        .strip_prefix("0b")
        .or_else(|| clean.strip_prefix("0B"))
    {
        u128::from_str_radix(bin, RADIX_BIN)
    } else {
        u128::from_str_radix(&clean, RADIX_DEC)
    };
    let mag = match res {
        Ok(v) => v,
        Err(_err) => return None,
    };
    if mag <= i128::MAX as u128 {
        Some(mag as i128)
    } else {
        None
    }
}

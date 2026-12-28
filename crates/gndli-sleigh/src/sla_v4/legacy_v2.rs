//! Read-only `.gisa` v2 `postcard` deserializer converting legacy nested `.sla` v4
//! tables into the flat-arena [`CompiledSleighTables`] representation.
//!
//! Field and enum-variant order strictly matches the `.gisa` v2 wire format so
//! previously exported `.gisa` v2 blobs continue to load cleanly and reject
//! malformed/cyclic legacy `RootLut16Table` arenas with the same invariants.

use std::cell::Cell;
use std::fmt;

use serde::Deserialize;
#[cfg(test)]
use serde::Serialize;
use serde::de::{Error as DeError, SeqAccess, Visitor};

use crate::context::ContextFieldDef;
use crate::error::SleighError;
use crate::model::{RegisterDef, SpaceDef};
use crate::sla_v4::CompiledSleighTables;
use crate::sla_v4::arena::{
    NONE_U32, PrintPiece, SlaArena, extend_bounded, push_bounded, span_since,
};
use crate::sla_v4::decode::MAX_SLA_DEPTH;
use crate::sla_v4::lut::{
    LUT_PAGE_BYTES, LUT_PAGE_LEN, LutEntry, MAX_CTX_ENTRIES, MAX_STAGE2_PAGES, RootLut16Table,
    RootLutOffsets, validate_lut_entries,
};
use crate::sla_v4::model::{
    ConstructTpl, Constructor, ContextChange, DecisionNode, FieldSpec, HandleTpl,
    MAX_SUBTABLE_CTORS, MAX_SYMBOLS, MaskWord, NamedTpl, OpTpl, OperandSym, PatBlock, PatExpr,
    PatPair, RawSpace, SlaSpec, SlaSymbol, SymbolKind, VarnodeTpl,
};

#[derive(Deserialize)]
#[cfg_attr(test, derive(Serialize))]
pub(crate) struct V2CompiledSleighTables {
    pub(crate) fingerprint: [u8; 32],
    pub(crate) exec_only: bool,
    pub(crate) spec: V2SlaSpec,
    pub(crate) root_lut: Option<V2RootLut16Table>,
}

#[derive(Deserialize)]
#[cfg_attr(test, derive(Serialize))]
pub(crate) struct V2SlaSpec {
    pub(crate) big_endian: bool,
    pub(crate) alignment: u32,
    pub(crate) unique_base: u64,
    pub(crate) unique_mask: u32,
    pub(crate) max_delay: u32,
    pub(crate) num_sections: u32,
    pub(crate) raw_spaces: Vec<Option<RawSpace>>,
    pub(crate) spaces: Vec<SpaceDef>,
    pub(crate) default_space_raw: u32,
    pub(crate) registers: Vec<RegisterDef>,
    pub(crate) context_fields: Vec<ContextFieldDef>,
    pub(crate) context_len: usize,
    pub(crate) user_ops: Vec<String>,
    pub(crate) symbols: Vec<V2SlaSymbol>,
    pub(crate) root_subtable_id: u32,
}

#[derive(Deserialize)]
#[cfg_attr(test, derive(Serialize))]
pub(crate) struct V2SlaSymbol {
    pub(crate) name: String,
    pub(crate) scope: u32,
    pub(crate) kind: V2SymbolKind,
}

thread_local! {
    static V2_DE_DEPTH: Cell<usize> = const { Cell::new(0) };
}

struct V2DepthGuard;

impl V2DepthGuard {
    fn enter<E: DeError>() -> Result<Self, E> {
        V2_DE_DEPTH.with(|cell| {
            let cur = cell.get();
            if cur >= MAX_SLA_DEPTH {
                return Err(E::custom(format!(
                    "legacy v2 nesting depth exceeds limit {MAX_SLA_DEPTH}"
                )));
            }
            cell.set(cur + 1);
            Ok(Self)
        })
    }
}

impl Drop for V2DepthGuard {
    fn drop(&mut self) {
        V2_DE_DEPTH.with(|cell| cell.set(cell.get().saturating_sub(1)));
    }
}

/// Depth-guarded `Box<T>` preventing stack overflow during recursive `postcard` decode.
#[cfg_attr(test, derive(Serialize), serde(transparent))]
pub(crate) struct DepthBox<T>(pub(crate) Box<T>);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for DepthBox<T> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let _guard = V2DepthGuard::enter::<D::Error>()?;
        Box::<T>::deserialize(deserializer).map(Self)
    }
}

fn de_guarded_children<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<V2DecisionNode>, D::Error> {
    let _guard = V2DepthGuard::enter::<D::Error>()?;
    Vec::<V2DecisionNode>::deserialize(deserializer)
}

#[derive(Deserialize)]
#[cfg_attr(test, derive(Serialize))]
pub(crate) enum V2PatExpr {
    TokenField(FieldSpec),
    ContextField(FieldSpec),
    Const(i64),
    Start,
    End,
    Next2,
    Operand {
        index: u32,
        table_id: u32,
        ctor_idx: u32,
    },
    Plus(DepthBox<Self>, DepthBox<Self>),
    Sub(DepthBox<Self>, DepthBox<Self>),
    Mult(DepthBox<Self>, DepthBox<Self>),
    Div(DepthBox<Self>, DepthBox<Self>),
    LeftShift(DepthBox<Self>, DepthBox<Self>),
    RightShift(DepthBox<Self>, DepthBox<Self>),
    And(DepthBox<Self>, DepthBox<Self>),
    Or(DepthBox<Self>, DepthBox<Self>),
    Xor(DepthBox<Self>, DepthBox<Self>),
    Minus(DepthBox<Self>),
    Not(DepthBox<Self>),
}

#[derive(Deserialize)]
#[cfg_attr(test, derive(Serialize))]
pub(crate) struct V2PatBlock {
    offset: u32,
    nonzero: u32,
    masks: Vec<(u32, u32)>,
}

#[derive(Default, Deserialize)]
#[cfg_attr(test, derive(Serialize))]
pub(crate) struct V2DisjointPat {
    ctx: Option<V2PatBlock>,
    inst: Option<V2PatBlock>,
}

#[derive(Default, Deserialize)]
#[cfg_attr(test, derive(Serialize))]
pub(crate) struct V2DecisionNode {
    pub(crate) start_bit: u32,
    pub(crate) size: u32,
    pub(crate) context_decision: bool,
    pub(crate) pairs: Vec<(V2DisjointPat, u32)>,
    #[serde(deserialize_with = "de_guarded_children")]
    pub(crate) children: Vec<V2DecisionNode>,
}

#[derive(Deserialize)]
#[cfg_attr(test, derive(Serialize))]
pub(crate) enum V2ContextChange {
    Op {
        word_idx: u32,
        shift: u32,
        mask: u32,
        expr: V2PatExpr,
    },
    Commit {
        sym_id: u32,
        word_idx: u32,
        mask: u32,
    },
}

#[derive(Deserialize)]
#[cfg_attr(test, derive(Serialize))]
pub(crate) enum V2PrintPiece {
    Literal(String),
    Operand(u32),
}

#[derive(Deserialize)]
#[cfg_attr(test, derive(Serialize))]
pub(crate) struct V2OpTpl {
    code: u32,
    output: Option<VarnodeTpl>,
    inputs: Vec<VarnodeTpl>,
}

#[derive(Deserialize)]
#[cfg_attr(test, derive(Serialize))]
pub(crate) struct V2ConstructTpl {
    delay_slot: u32,
    num_labels: u32,
    section_id: i32,
    result: Option<HandleTpl>,
    ops: Vec<V2OpTpl>,
}

#[derive(Deserialize)]
#[cfg_attr(test, derive(Serialize))]
pub(crate) struct V2Constructor {
    operands: Vec<u32>,
    print_pieces: Vec<V2PrintPiece>,
    first_whitespace: i32,
    min_len: u32,
    context_changes: Vec<V2ContextChange>,
    main_tpl: Option<V2ConstructTpl>,
    named_tpls: Vec<(u32, V2ConstructTpl)>,
}

#[derive(Deserialize)]
#[cfg_attr(test, derive(Serialize))]
pub(crate) struct V2OperandSym {
    rel_offset: i32,
    offset_base: i32,
    min_len: u32,
    subsym_id: Option<u32>,
    def_expr: Option<V2PatExpr>,
}

#[derive(Deserialize)]
#[cfg_attr(test, derive(Serialize))]
pub(crate) enum V2SymbolKind {
    Empty,
    UserOp,
    Varnode {
        raw_space: u32,
        offset: u64,
        size: u32,
    },
    Context {
        varnode_id: u32,
        low: u8,
        high: u8,
        flow: bool,
        field: FieldSpec,
    },
    Value {
        expr: V2PatExpr,
    },
    Name {
        expr: V2PatExpr,
        names: Vec<String>,
    },
    ValueMap {
        expr: V2PatExpr,
        values: Vec<i64>,
    },
    VarList {
        expr: V2PatExpr,
        varnode_ids: Vec<Option<u32>>,
    },
    Operand(V2OperandSym),
    Subtable {
        constructors: Vec<V2Constructor>,
        decision: Option<V2DecisionNode>,
    },
    Start,
    End,
    Next2,
    Epsilon,
}

mod serde_v2_lut256 {
    use super::*;

    #[cfg(test)]
    pub(super) fn serialize<S: serde::Serializer>(
        arr: &[LutEntry; LUT_PAGE_LEN],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut buf = [0u8; LUT_PAGE_BYTES];
        for (i, entry) in arr.iter().enumerate() {
            let off = i * 4;
            buf[off..off + 4].copy_from_slice(&entry.raw().to_le_bytes());
        }
        serializer.serialize_bytes(&buf)
    }

    pub(super) fn deserialize<'de, D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> Result<[LutEntry; LUT_PAGE_LEN], D::Error> {
        struct Lut256Visitor;
        impl<'de> Visitor<'de> for Lut256Visitor {
            type Value = [LutEntry; LUT_PAGE_LEN];

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("1024 little-endian bytes representing 256 LUT entries")
            }

            fn visit_bytes<E: DeError>(self, v: &[u8]) -> Result<Self::Value, E> {
                if v.len() != LUT_PAGE_BYTES {
                    return Err(E::invalid_length(v.len(), &self));
                }
                let mut out = [LutEntry::NO_MATCH; LUT_PAGE_LEN];
                let (chunks, rem) = v.as_chunks::<4>();
                debug_assert!(rem.is_empty());
                for (slot, c) in out.iter_mut().zip(chunks.iter()) {
                    *slot = LutEntry::from_raw(u32::from_le_bytes(*c));
                }
                Ok(out)
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut buf = [0u8; LUT_PAGE_BYTES];
                for (i, slot) in buf.iter_mut().enumerate() {
                    *slot = seq
                        .next_element()?
                        .ok_or_else(|| A::Error::invalid_length(i, &self))?;
                }
                self.visit_bytes(&buf)
            }
        }
        deserializer.deserialize_bytes(Lut256Visitor)
    }
}

#[derive(Deserialize)]
#[cfg_attr(test, derive(Serialize))]
pub(crate) struct V2FlatDecisionNode {
    pub(crate) start_bit: u32,
    pub(crate) size: u32,
    pub(crate) context_decision: bool,
    pub(crate) pairs: Vec<(V2DisjointPat, u32)>,
    pub(crate) children_start: u32,
    pub(crate) children_len: u32,
}

#[derive(Deserialize)]
#[cfg_attr(test, derive(Serialize))]
pub(crate) struct V2LutPage(#[serde(with = "serde_v2_lut256")] [LutEntry; LUT_PAGE_LEN]);

#[derive(Deserialize)]
#[cfg_attr(test, derive(Serialize))]
pub(crate) struct V2Lut2Stage {
    offsets: RootLutOffsets,
    #[serde(with = "serde_v2_lut256")]
    stage1: [LutEntry; LUT_PAGE_LEN],
}

#[derive(Deserialize)]
#[cfg_attr(test, derive(Serialize))]
pub(crate) struct V2RootLut16Table {
    pub(crate) arena: Vec<V2FlatDecisionNode>,
    pub(crate) entries: Vec<(u32, V2Lut2Stage)>,
    pub(crate) stage2: Vec<V2LutPage>,
}

impl V2RootLut16Table {
    fn validate(&self) -> Result<(), SleighError> {
        if self.arena.is_empty() {
            return Err(SleighError::Cache(
                "cached RootLut16Table arena is empty".to_string(),
            ));
        }
        if self.entries.len() > MAX_CTX_ENTRIES || self.stage2.len() > MAX_STAGE2_PAGES {
            return Err(SleighError::Cache(
                "cached RootLut16Table exceeds configured capacity".to_string(),
            ));
        }
        let arena_len = self.arena.len();
        let stage2_len = self.stage2.len();
        for (idx, node) in self.arena.iter().enumerate() {
            let _unused = (
                node.start_bit,
                node.size,
                node.context_decision,
                node.pairs.len(),
            );
            let end = (node.children_start as usize).checked_add(node.children_len as usize);
            if end.is_none_or(|e| e > arena_len) {
                return Err(SleighError::Cache(
                    "cached RootLut16Table child slice out of bounds".to_string(),
                ));
            }
            if node.children_len > 0 && (node.children_start as usize) <= idx {
                return Err(SleighError::Cache(format!(
                    "cached RootLut16Table node {idx} has non-forward child slice starting at {}",
                    node.children_start
                )));
            }
        }
        let mut prev_idx: Option<u32> = None;
        for (start_idx, lut) in &self.entries {
            let _off = lut.offsets;
            if (*start_idx as usize) >= arena_len {
                return Err(SleighError::Cache(
                    "cached RootLut16Table entry index out of bounds".to_string(),
                ));
            }
            if prev_idx.is_some_and(|p| *start_idx <= p) {
                return Err(SleighError::Cache(
                    "cached RootLut16Table entries are not strictly sorted".to_string(),
                ));
            }
            prev_idx = Some(*start_idx);
            validate_lut_entries(&lut.stage1, arena_len, stage2_len, true)?;
        }
        for page in &self.stage2 {
            validate_lut_entries(&page.0, arena_len, stage2_len, false)?;
        }
        Ok(())
    }
}

impl V2CompiledSleighTables {
    /// Validates legacy v2 `RootLut16Table` invariants and flattens the nested v2 spec
    /// into [`CompiledSleighTables`].
    pub(crate) fn into_tables(self) -> Result<CompiledSleighTables, SleighError> {
        let had_lut = match &self.root_lut {
            Some(lut) => {
                lut.validate()?;
                true
            }
            None => false,
        };
        let v2 = self.spec;
        if v2.symbols.len() > MAX_SYMBOLS as usize {
            return Err(SleighError::Cache(format!(
                "cached symbols length {} exceeds limit {MAX_SYMBOLS}",
                v2.symbols.len()
            )));
        }
        let mut arena = SlaArena::default();
        let mut child_stack = Vec::new();
        let mut symbols = Vec::with_capacity(v2.symbols.len());
        for sym in v2.symbols {
            let name = arena.push_str(&sym.name)?;
            let kind = convert_symbol_kind(sym.kind, &mut arena, &mut child_stack)?;
            symbols.push(SlaSymbol {
                name,
                scope: sym.scope,
                kind,
            });
        }
        let spec = SlaSpec {
            big_endian: v2.big_endian,
            alignment: v2.alignment,
            unique_base: v2.unique_base,
            unique_mask: v2.unique_mask,
            max_delay: v2.max_delay,
            num_sections: v2.num_sections,
            raw_spaces: v2.raw_spaces,
            spaces: v2.spaces,
            default_space_raw: v2.default_space_raw,
            registers: v2.registers,
            context_fields: v2.context_fields,
            context_len: v2.context_len,
            user_ops: v2.user_ops,
            symbols,
            arena,
            root_subtable_id: v2.root_subtable_id,
        };
        let root_lut = if had_lut {
            match spec
                .symbols
                .get(spec.root_subtable_id as usize)
                .map(|s| &s.kind)
            {
                Some(SymbolKind::Subtable { decision, .. }) if *decision != NONE_U32 => {
                    RootLut16Table::build(&spec.arena, *decision)
                }
                _ => None,
            }
        } else {
            None
        };
        Ok(CompiledSleighTables {
            fingerprint: self.fingerprint,
            exec_only: self.exec_only,
            spec,
            root_lut,
        })
    }
}

fn convert_symbol_kind(
    kind: V2SymbolKind,
    arena: &mut SlaArena,
    child_stack: &mut Vec<u32>,
) -> Result<SymbolKind, SleighError> {
    match kind {
        V2SymbolKind::Empty => Ok(SymbolKind::Empty),
        V2SymbolKind::UserOp => Ok(SymbolKind::UserOp),
        V2SymbolKind::Varnode {
            raw_space,
            offset,
            size,
        } => Ok(SymbolKind::Varnode {
            raw_space,
            offset,
            size,
        }),
        V2SymbolKind::Context {
            varnode_id,
            low,
            high,
            flow,
            field,
        } => {
            let field_idx = push_bounded(&mut arena.fields, field, "fields")?;
            Ok(SymbolKind::Context {
                varnode_id,
                low,
                high,
                flow,
                field_idx,
            })
        }
        V2SymbolKind::Value { expr } => Ok(SymbolKind::Value {
            expr: convert_pat_expr(&expr, arena, 1)?,
        }),
        V2SymbolKind::Name { expr, names } => {
            let expr_idx = convert_pat_expr(&expr, arena, 1)?;
            let start = arena.name_spans.len() as u32;
            for nm in names {
                let sp = arena.push_str(&nm)?;
                let _idx = push_bounded(&mut arena.name_spans, sp, "name_spans")?;
            }
            Ok(SymbolKind::Name {
                expr: expr_idx,
                names: span_since(start, arena.name_spans.len()),
            })
        }
        V2SymbolKind::ValueMap { expr, values } => {
            let expr_idx = convert_pat_expr(&expr, arena, 1)?;
            let span = extend_bounded(&mut arena.value_maps, &values, "value_maps")?;
            Ok(SymbolKind::ValueMap {
                expr: expr_idx,
                values: span,
            })
        }
        V2SymbolKind::VarList { expr, varnode_ids } => {
            let expr_idx = convert_pat_expr(&expr, arena, 1)?;
            let start = arena.var_lists.len() as u32;
            for vid in varnode_ids {
                let raw = match vid {
                    Some(id) if id == NONE_U32 => {
                        return Err(SleighError::Cache(
                            "legacy v2 VarList symbol id collides with sentinel".to_string(),
                        ));
                    }
                    Some(id) => id,
                    None => NONE_U32,
                };
                let _idx = push_bounded(&mut arena.var_lists, raw, "var_lists")?;
            }
            Ok(SymbolKind::VarList {
                expr: expr_idx,
                varnode_ids: span_since(start, arena.var_lists.len()),
            })
        }
        V2SymbolKind::Operand(op) => {
            let subsym_id = match op.subsym_id {
                Some(id) if id == NONE_U32 => {
                    return Err(SleighError::Cache(
                        "legacy v2 Operand subsym_id collides with sentinel".to_string(),
                    ));
                }
                Some(id) => id,
                None => NONE_U32,
            };
            let def_expr = match op.def_expr {
                Some(ref e) => convert_pat_expr(e, arena, 1)?,
                None => NONE_U32,
            };
            Ok(SymbolKind::Operand(OperandSym {
                rel_offset: op.rel_offset,
                offset_base: op.offset_base,
                min_len: op.min_len,
                subsym_id,
                def_expr,
            }))
        }
        V2SymbolKind::Subtable {
            constructors,
            decision,
        } => {
            if constructors.len() > MAX_SUBTABLE_CTORS as usize {
                return Err(SleighError::Cache(format!(
                    "legacy v2 subtable constructor count {} exceeds limit {MAX_SUBTABLE_CTORS}",
                    constructors.len()
                )));
            }
            let start = arena.constructors.len() as u32;
            for ctor in constructors {
                let flat = convert_constructor(ctor, arena)?;
                let _idx = push_bounded(&mut arena.constructors, flat, "constructors")?;
            }
            let ctor_span = span_since(start, arena.constructors.len());
            let dec_idx = match decision {
                Some(ref d) => convert_decision(d, arena, child_stack, 1)?,
                None => NONE_U32,
            };
            Ok(SymbolKind::Subtable {
                constructors: ctor_span,
                decision: dec_idx,
            })
        }
        V2SymbolKind::Start => Ok(SymbolKind::Start),
        V2SymbolKind::End => Ok(SymbolKind::End),
        V2SymbolKind::Next2 => Ok(SymbolKind::Next2),
        V2SymbolKind::Epsilon => Ok(SymbolKind::Epsilon),
    }
}

fn convert_pat_expr(
    expr: &V2PatExpr,
    arena: &mut SlaArena,
    depth: usize,
) -> Result<u32, SleighError> {
    if depth > MAX_SLA_DEPTH {
        return Err(SleighError::Cache(
            "legacy v2 PatExpr exceeds maximum nesting depth".to_string(),
        ));
    }
    let node = match expr {
        V2PatExpr::TokenField(fs) => {
            PatExpr::TokenField(push_bounded(&mut arena.fields, *fs, "fields")?)
        }
        V2PatExpr::ContextField(fs) => {
            PatExpr::ContextField(push_bounded(&mut arena.fields, *fs, "fields")?)
        }
        V2PatExpr::Const(v) => PatExpr::Const(*v),
        V2PatExpr::Start => PatExpr::Start,
        V2PatExpr::End => PatExpr::End,
        V2PatExpr::Next2 => PatExpr::Next2,
        V2PatExpr::Operand {
            index,
            table_id,
            ctor_idx,
        } => PatExpr::Operand {
            index: *index,
            table_id: *table_id,
            ctor_idx: *ctor_idx,
        },
        V2PatExpr::Minus(a) => PatExpr::Minus(convert_pat_expr(&a.0, arena, depth + 1)?),
        V2PatExpr::Not(a) => PatExpr::Not(convert_pat_expr(&a.0, arena, depth + 1)?),
        V2PatExpr::Plus(a, b) => PatExpr::Plus(
            convert_pat_expr(&a.0, arena, depth + 1)?,
            convert_pat_expr(&b.0, arena, depth + 1)?,
        ),
        V2PatExpr::Sub(a, b) => PatExpr::Sub(
            convert_pat_expr(&a.0, arena, depth + 1)?,
            convert_pat_expr(&b.0, arena, depth + 1)?,
        ),
        V2PatExpr::Mult(a, b) => PatExpr::Mult(
            convert_pat_expr(&a.0, arena, depth + 1)?,
            convert_pat_expr(&b.0, arena, depth + 1)?,
        ),
        V2PatExpr::Div(a, b) => PatExpr::Div(
            convert_pat_expr(&a.0, arena, depth + 1)?,
            convert_pat_expr(&b.0, arena, depth + 1)?,
        ),
        V2PatExpr::LeftShift(a, b) => PatExpr::LeftShift(
            convert_pat_expr(&a.0, arena, depth + 1)?,
            convert_pat_expr(&b.0, arena, depth + 1)?,
        ),
        V2PatExpr::RightShift(a, b) => PatExpr::RightShift(
            convert_pat_expr(&a.0, arena, depth + 1)?,
            convert_pat_expr(&b.0, arena, depth + 1)?,
        ),
        V2PatExpr::And(a, b) => PatExpr::And(
            convert_pat_expr(&a.0, arena, depth + 1)?,
            convert_pat_expr(&b.0, arena, depth + 1)?,
        ),
        V2PatExpr::Or(a, b) => PatExpr::Or(
            convert_pat_expr(&a.0, arena, depth + 1)?,
            convert_pat_expr(&b.0, arena, depth + 1)?,
        ),
        V2PatExpr::Xor(a, b) => PatExpr::Xor(
            convert_pat_expr(&a.0, arena, depth + 1)?,
            convert_pat_expr(&b.0, arena, depth + 1)?,
        ),
    };
    push_bounded(&mut arena.pat_exprs, node, "pat_exprs")
}

fn convert_pat_block(pb: &V2PatBlock, arena: &mut SlaArena) -> Result<u32, SleighError> {
    let start = arena.mask_words.len() as u32;
    for &(mask, val) in &pb.masks {
        let _idx = push_bounded(&mut arena.mask_words, MaskWord { mask, val }, "mask_words")?;
    }
    let flat = PatBlock {
        offset: pb.offset,
        nonzero: pb.nonzero,
        masks: span_since(start, arena.mask_words.len()),
    };
    push_bounded(&mut arena.pat_blocks, flat, "pat_blocks")
}

fn convert_decision(
    node: &V2DecisionNode,
    arena: &mut SlaArena,
    child_stack: &mut Vec<u32>,
    depth: usize,
) -> Result<u32, SleighError> {
    if depth > MAX_SLA_DEPTH {
        return Err(SleighError::Cache(
            "legacy v2 DecisionNode exceeds maximum nesting depth".to_string(),
        ));
    }
    let slot = push_bounded(&mut arena.decisions, DecisionNode::default(), "decisions")?;
    let pairs_start = arena.pat_pairs.len() as u32;
    for (pat, ctor_idx) in &node.pairs {
        let ctx = match &pat.ctx {
            Some(pb) => convert_pat_block(pb, arena)?,
            None => NONE_U32,
        };
        let inst = match &pat.inst {
            Some(pb) => convert_pat_block(pb, arena)?,
            None => NONE_U32,
        };
        let _idx = push_bounded(
            &mut arena.pat_pairs,
            PatPair {
                ctx,
                inst,
                ctor_idx: *ctor_idx,
            },
            "pat_pairs",
        )?;
    }
    let pairs = span_since(pairs_start, arena.pat_pairs.len());

    let stack_base = child_stack.len();
    for child in &node.children {
        let cid = convert_decision(child, arena, child_stack, depth + 1)?;
        child_stack.push(cid);
    }
    let children = extend_bounded(
        &mut arena.decision_children,
        &child_stack[stack_base..],
        "decision_children",
    )?;
    child_stack.truncate(stack_base);

    arena.decisions[slot as usize] = DecisionNode {
        start_bit: node.start_bit,
        size: node.size,
        pairs,
        children,
        context_decision: node.context_decision,
    };
    Ok(slot)
}

fn convert_construct_tpl(tpl: V2ConstructTpl, arena: &mut SlaArena) -> Result<u32, SleighError> {
    let result = match tpl.result {
        Some(h) => {
            let packed = arena.pack_handle(h)?;
            push_bounded(&mut arena.handle_tpls, packed, "handle_tpls")?
        }
        None => NONE_U32,
    };
    let ops_start = arena.op_tpls.len() as u32;
    for op in tpl.ops {
        let output = match op.output {
            Some(vn) => {
                let packed = arena.pack_varnode(vn)?;
                push_bounded(&mut arena.varnode_tpls, packed, "varnode_tpls")?
            }
            None => NONE_U32,
        };
        let inp_start = arena.varnode_tpls.len() as u32;
        for inp in op.inputs {
            let packed = arena.pack_varnode(inp)?;
            let _idx = push_bounded(&mut arena.varnode_tpls, packed, "varnode_tpls")?;
        }
        let inputs = span_since(inp_start, arena.varnode_tpls.len());
        let _idx = push_bounded(
            &mut arena.op_tpls,
            OpTpl {
                code: op.code,
                output,
                inputs,
            },
            "op_tpls",
        )?;
    }
    let ops = span_since(ops_start, arena.op_tpls.len());
    push_bounded(
        &mut arena.construct_tpls,
        ConstructTpl {
            delay_slot: tpl.delay_slot,
            num_labels: tpl.num_labels,
            section_id: tpl.section_id,
            result,
            ops,
        },
        "construct_tpls",
    )
}

fn convert_constructor(
    ctor: V2Constructor,
    arena: &mut SlaArena,
) -> Result<Constructor, SleighError> {
    let operands = extend_bounded(&mut arena.operands, &ctor.operands, "operands")?;
    let pp_start = arena.print_pieces.len() as u32;
    for piece in ctor.print_pieces {
        let flat = match piece {
            V2PrintPiece::Literal(s) => PrintPiece::literal(arena.push_str(&s)?),
            V2PrintPiece::Operand(idx) => PrintPiece::operand(idx),
        };
        let _idx = push_bounded(&mut arena.print_pieces, flat, "print_pieces")?;
    }
    let print_pieces = span_since(pp_start, arena.print_pieces.len());

    let cc_start = arena.context_changes.len() as u32;
    for ch in ctor.context_changes {
        let flat = match ch {
            V2ContextChange::Op {
                word_idx,
                shift,
                mask,
                expr,
            } => ContextChange::Op {
                word_idx,
                shift,
                mask,
                expr: convert_pat_expr(&expr, arena, 1)?,
            },
            V2ContextChange::Commit {
                sym_id,
                word_idx,
                mask,
            } => ContextChange::Commit {
                sym_id,
                word_idx,
                mask,
            },
        };
        let _idx = push_bounded(&mut arena.context_changes, flat, "context_changes")?;
    }
    let context_changes = span_since(cc_start, arena.context_changes.len());

    let main_tpl = match ctor.main_tpl {
        Some(t) => convert_construct_tpl(t, arena)?,
        None => NONE_U32,
    };
    let nt_start = arena.named_tpls.len() as u32;
    for (section_id, t) in ctor.named_tpls {
        let tpl_idx = convert_construct_tpl(t, arena)?;
        let _idx = push_bounded(
            &mut arena.named_tpls,
            NamedTpl {
                section_id,
                tpl_idx,
            },
            "named_tpls",
        )?;
    }
    let named_tpls = span_since(nt_start, arena.named_tpls.len());

    Ok(Constructor {
        operands,
        print_pieces,
        context_changes,
        named_tpls,
        first_whitespace: ctor.first_whitespace,
        min_len: ctor.min_len,
        main_tpl,
    })
}

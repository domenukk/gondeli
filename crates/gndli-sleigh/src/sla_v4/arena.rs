//! Contiguous, index-addressed flat arenas backing [`super::model::SlaSpec`].
//!
//! Replaces hundreds of thousands of per-node `Vec`, `Box`, and `String` allocations
//! with a handful of flat `Vec<T>` pools and a single UTF-8 string pool, enabling
//! fast single-pass `.sla` v4 parsing, bulk little-endian `.gisa` v3 loading, and
//! `O(1)`-allocation drops under `#![forbid(unsafe_code)]`.

use crate::error::SleighError;
use crate::sla_v4::decode::MAX_SLA_DEPTH;
use crate::sla_v4::model::{
    ConstTpl, ConstructTpl, Constructor, ContextChange, DecisionNode, FieldSpec, HandleTpl,
    MAX_TPL_LABELS, MaskWord, NamedTpl, OpTpl, PatBlock, PatExpr, PatPair, VarnodeTpl,
};

/// Sentinel `u32` denoting an absent optional arena or symbol index.
pub(crate) const NONE_U32: u32 = u32::MAX;

/// Hard upper bound on any single flat arena pool length (strictly below [`CONST_PAYLOAD_MAX`]).
pub(crate) const MAX_ARENA_ITEMS: u32 = 16_000_000;

/// Hard upper bound on the concatenated UTF-8 string pool length (64 MiB).
pub(crate) const MAX_STRINGS_BYTES: u32 = 64 * 1024 * 1024;

/// Cap applied to `inflated_len` when computing cold-parse preallocation hints (8 MiB).
const MAX_PREALLOC_BASE_BYTES: usize = 8 * 1024 * 1024;

// Preallocation divisors derived from representative `.sla` v4 element densities.
const HINT_DIV_STRINGS_FULL: usize = 16;
const HINT_DIV_STRINGS_EXEC: usize = 128;
const HINT_DIV_VARNODE_TPLS: usize = 48;
const HINT_DIV_OP_TPLS: usize = 104;
const HINT_DIV_CTORS: usize = 512;
const HINT_DIV_OPERANDS: usize = 220;
const HINT_DIV_PRINT_PIECES: usize = 110;
const HINT_DIV_PAT_BLOCKS: usize = 128;
const HINT_DIV_PAT_PAIRS: usize = 200;
const HINT_DIV_DECISIONS: usize = 256;
const HINT_DIV_PAT_EXPRS: usize = 1024;
const HINT_DIV_FIELDS: usize = 2048;

// `PackedConstTpl` 4-bit tag layout. Even tags 0, 2, 4, 6 are unconditionally valid
// inline encodings for every 28-bit payload (`raw & CONST_INLINE_FAST_MASK == 0`).
const CONST_TAG_MASK: u32 = 0x0f;
const CONST_INLINE_FAST_MASK: u32 = 0x09;
const CONST_PAYLOAD_SHIFT: u32 = 4;
const CONST_PAYLOAD_MAX: u32 = (1u32 << 28) - 1;

const CT_REAL: u32 = 0;
const CT_REAL_BIG: u32 = 1;
const CT_HANDLE: u32 = 2;
const CT_HANDLE_BIG: u32 = 3;
const CT_SPACE_ID: u32 = 4;
const CT_SPACE_ID_BIG: u32 = 5;
const CT_RELATIVE: u32 = 6;
const CT_RELATIVE_BIG: u32 = 7;
const CT_SIMPLE: u32 = 8;

const HANDLE_SEL_MASK: u32 = 0x03;
const HANDLE_IDX_SHIFT: u32 = 2;
const HANDLE_IDX_MASK: u32 = 0x3f;
const HANDLE_PLUS_SHIFT: u32 = 8;
const HANDLE_PLUS_MAX: u64 = (1u64 << 20) - 1;

const SIMPLE_START: u32 = 0;
const SIMPLE_NEXT: u32 = 1;
const SIMPLE_NEXT2: u32 = 2;
const SIMPLE_CUR_SPACE: u32 = 3;
const SIMPLE_CUR_SPACE_SIZE: u32 = 4;
const SIMPLE_FLOW_REF: u32 = 5;
const SIMPLE_FLOW_REF_SIZE: u32 = 6;
const SIMPLE_FLOW_DEST: u32 = 7;
const SIMPLE_FLOW_DEST_SIZE: u32 = 8;

/// Half-open index range `[start, start + len)` inside a flat arena `Vec<T>`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Span {
    pub start: u32,
    pub len: u32,
}

impl Span {
    /// Empty span anchored at offset `0`.
    pub(crate) const EMPTY: Self = Self { start: 0, len: 0 };

    #[inline]
    pub(crate) const fn len(self) -> usize {
        self.len as usize
    }

    #[inline]
    pub(crate) fn is_valid(self, pool_len: usize) -> bool {
        (self.start as usize)
            .checked_add(self.len as usize)
            .is_some_and(|end| end <= pool_len)
    }

    #[inline]
    pub(crate) fn slice<T>(self, pool: &[T]) -> &[T] {
        let start = self.start as usize;
        let end = start + self.len as usize;
        &pool[start..end]
    }
}

/// Half-open UTF-8 byte range `[start, start + len)` inside [`SlaArena::strings`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct StrSpan {
    pub start: u32,
    pub len: u32,
}

impl StrSpan {
    /// Empty string span.
    pub(crate) const EMPTY: Self = Self { start: 0, len: 0 };

    #[inline]
    pub(crate) fn is_valid(self, strings: &str, is_ascii: bool) -> bool {
        let start = self.start as usize;
        let Some(end) = start.checked_add(self.len as usize) else {
            return false;
        };
        if end > strings.len() {
            return false;
        }
        is_ascii || (strings.is_char_boundary(start) && strings.is_char_boundary(end))
    }

    #[inline]
    pub(crate) fn as_str(self, strings: &str) -> &str {
        let start = self.start as usize;
        let end = start + self.len as usize;
        &strings[start..end]
    }
}

/// Compact 8-byte display-template piece: `b == NONE_U32` encodes `Operand(a)`,
/// otherwise `Literal(StrSpan { start: a, len: b })`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PrintPiece {
    pub a: u32,
    pub b: u32,
}

/// Borrowed view of a [`PrintPiece`] resolved against [`SlaArena::strings`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrintPieceView<'a> {
    Literal(&'a str),
    Operand(u32),
}

impl PrintPiece {
    #[inline]
    pub(crate) const fn literal(span: StrSpan) -> Self {
        Self {
            a: span.start,
            b: span.len,
        }
    }

    #[inline]
    pub(crate) const fn operand(index: u32) -> Self {
        Self {
            a: index,
            b: NONE_U32,
        }
    }

    #[inline]
    pub(crate) fn view(self, strings: &str) -> PrintPieceView<'_> {
        if self.b == NONE_U32 {
            PrintPieceView::Operand(self.a)
        } else {
            PrintPieceView::Literal(
                StrSpan {
                    start: self.a,
                    len: self.b,
                }
                .as_str(strings),
            )
        }
    }
}

/// Overflow entry for [`ConstTpl::Handle`] values exceeding the inline 28-bit encoding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BigHandle {
    pub plus: u64,
    pub index: u32,
    pub select: u8,
}

/// 4-byte packed representation of [`ConstTpl`] (6x smaller than the unpacked enum).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub(crate) struct PackedConstTpl(pub(crate) u32);

/// 12-byte packed representation of [`VarnodeTpl`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PackedVarnodeTpl {
    pub space: PackedConstTpl,
    pub offset: PackedConstTpl,
    pub size: PackedConstTpl,
}

/// 28-byte packed representation of [`HandleTpl`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PackedHandleTpl {
    pub space: PackedConstTpl,
    pub size: PackedConstTpl,
    pub ptr_space: PackedConstTpl,
    pub ptr_offset: PackedConstTpl,
    pub ptr_size: PackedConstTpl,
    pub temp_space: PackedConstTpl,
    pub temp_offset: PackedConstTpl,
}

/// Summary carried from [`SlaArena::validate`] into `SlaSpec::validate_limits` so
/// symbol-level string bytes and `PatExpr` root ownership share the same `O(N)` bounds.
pub(crate) struct ArenaValidation {
    pub is_ascii: bool,
    pub used_str_bytes: usize,
    pub used_exprs: Vec<bool>,
}

/// Contiguous storage pools shared by every symbol, constructor, template, and
/// decision tree inside a single [`super::model::SlaSpec`].
#[derive(Clone, Debug, Default)]
pub(crate) struct SlaArena {
    pub strings: String,
    pub big_u64: Vec<u64>,
    pub big_handles: Vec<BigHandle>,
    pub fields: Vec<FieldSpec>,
    pub pat_exprs: Vec<PatExpr>,
    pub mask_words: Vec<MaskWord>,
    pub pat_blocks: Vec<PatBlock>,
    pub pat_pairs: Vec<PatPair>,
    pub decision_children: Vec<u32>,
    pub decisions: Vec<DecisionNode>,
    pub varnode_tpls: Vec<PackedVarnodeTpl>,
    pub op_tpls: Vec<OpTpl>,
    pub handle_tpls: Vec<PackedHandleTpl>,
    pub construct_tpls: Vec<ConstructTpl>,
    pub named_tpls: Vec<NamedTpl>,
    pub operands: Vec<u32>,
    pub print_pieces: Vec<PrintPiece>,
    pub context_changes: Vec<ContextChange>,
    pub constructors: Vec<Constructor>,
    pub name_spans: Vec<StrSpan>,
    pub value_maps: Vec<i64>,
    pub var_lists: Vec<u32>,
}

#[inline]
pub(crate) fn push_bounded<T>(
    pool: &mut Vec<T>,
    item: T,
    label: &'static str,
) -> Result<u32, SleighError> {
    if pool.len() >= MAX_ARENA_ITEMS as usize {
        return Err(SleighError::SlaFormat(format!(
            "arena pool `{label}` exceeds limit {MAX_ARENA_ITEMS}"
        )));
    }
    let idx = pool.len() as u32;
    pool.push(item);
    Ok(idx)
}

#[inline]
pub(crate) fn extend_bounded<T: Copy>(
    pool: &mut Vec<T>,
    items: &[T],
    label: &'static str,
) -> Result<Span, SleighError> {
    if items.is_empty() {
        return Ok(Span::EMPTY);
    }
    let new_len = pool.len().checked_add(items.len());
    if new_len.is_none_or(|n| n > MAX_ARENA_ITEMS as usize) {
        return Err(SleighError::SlaFormat(format!(
            "arena pool `{label}` exceeds limit {MAX_ARENA_ITEMS}"
        )));
    }
    let start = pool.len() as u32;
    pool.extend_from_slice(items);
    Ok(Span {
        start,
        len: items.len() as u32,
    })
}

#[inline]
pub(crate) fn span_since(start: u32, current_len: usize) -> Span {
    let len = (current_len as u32) - start;
    if len == 0 {
        Span::EMPTY
    } else {
        Span { start, len }
    }
}

impl SlaArena {
    /// Creates an arena pre-sized proportionally to an inflated `.sla` v4 byte length,
    /// capped conservatively so untrusted streams cannot trigger excessive preallocation.
    pub(crate) fn with_capacity_for_inflated(inflated_len: usize, exec_only: bool) -> Self {
        let base = inflated_len.min(MAX_PREALLOC_BASE_BYTES);
        let str_cap = if exec_only {
            base / HINT_DIV_STRINGS_EXEC
        } else {
            base / HINT_DIV_STRINGS_FULL
        };
        let print_cap = if exec_only {
            0
        } else {
            base / HINT_DIV_PRINT_PIECES
        };
        Self {
            strings: String::with_capacity(str_cap),
            big_u64: Vec::new(),
            big_handles: Vec::new(),
            fields: Vec::with_capacity(base / HINT_DIV_FIELDS),
            pat_exprs: Vec::with_capacity(base / HINT_DIV_PAT_EXPRS),
            mask_words: Vec::with_capacity(base / HINT_DIV_PAT_BLOCKS),
            pat_blocks: Vec::with_capacity(base / HINT_DIV_PAT_BLOCKS),
            pat_pairs: Vec::with_capacity(base / HINT_DIV_PAT_PAIRS),
            decision_children: Vec::with_capacity(base / HINT_DIV_DECISIONS),
            decisions: Vec::with_capacity(base / HINT_DIV_DECISIONS),
            varnode_tpls: Vec::with_capacity(base / HINT_DIV_VARNODE_TPLS),
            op_tpls: Vec::with_capacity(base / HINT_DIV_OP_TPLS),
            handle_tpls: Vec::new(),
            construct_tpls: Vec::with_capacity(base / HINT_DIV_CTORS),
            named_tpls: Vec::new(),
            operands: Vec::with_capacity(base / HINT_DIV_OPERANDS),
            print_pieces: Vec::with_capacity(print_cap),
            context_changes: Vec::new(),
            constructors: Vec::with_capacity(base / HINT_DIV_CTORS),
            name_spans: Vec::new(),
            value_maps: Vec::new(),
            var_lists: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn push_str(&mut self, s: &str) -> Result<StrSpan, SleighError> {
        if s.is_empty() {
            return Ok(StrSpan::EMPTY);
        }
        let new_len = self.strings.len().checked_add(s.len());
        if new_len.is_none_or(|n| n > MAX_STRINGS_BYTES as usize) {
            return Err(SleighError::SlaFormat(format!(
                "string pool exceeds limit {MAX_STRINGS_BYTES} bytes"
            )));
        }
        let start = self.strings.len() as u32;
        self.strings.push_str(s);
        Ok(StrSpan {
            start,
            len: s.len() as u32,
        })
    }

    #[inline]
    pub(crate) fn str(&self, span: StrSpan) -> &str {
        span.as_str(&self.strings)
    }

    #[inline]
    pub(crate) fn pack_const(&mut self, ct: ConstTpl) -> Result<PackedConstTpl, SleighError> {
        let raw = match ct {
            ConstTpl::Real(v) => {
                if v <= u64::from(CONST_PAYLOAD_MAX) {
                    ((v as u32) << CONST_PAYLOAD_SHIFT) | CT_REAL
                } else {
                    let idx = push_bounded(&mut self.big_u64, v, "big_u64")?;
                    (idx << CONST_PAYLOAD_SHIFT) | CT_REAL_BIG
                }
            }
            ConstTpl::Handle {
                index,
                select,
                plus,
            } => {
                if u32::from(select) <= HANDLE_SEL_MASK
                    && index <= HANDLE_IDX_MASK
                    && plus <= HANDLE_PLUS_MAX
                {
                    let payload = u32::from(select)
                        | (index << HANDLE_IDX_SHIFT)
                        | ((plus as u32) << HANDLE_PLUS_SHIFT);
                    (payload << CONST_PAYLOAD_SHIFT) | CT_HANDLE
                } else {
                    let idx = push_bounded(
                        &mut self.big_handles,
                        BigHandle {
                            plus,
                            index,
                            select,
                        },
                        "big_handles",
                    )?;
                    (idx << CONST_PAYLOAD_SHIFT) | CT_HANDLE_BIG
                }
            }
            ConstTpl::SpaceId(id) => {
                if id <= CONST_PAYLOAD_MAX {
                    (id << CONST_PAYLOAD_SHIFT) | CT_SPACE_ID
                } else {
                    let idx = push_bounded(&mut self.big_u64, u64::from(id), "big_u64")?;
                    (idx << CONST_PAYLOAD_SHIFT) | CT_SPACE_ID_BIG
                }
            }
            ConstTpl::Relative(v) => {
                if v <= u64::from(CONST_PAYLOAD_MAX) {
                    ((v as u32) << CONST_PAYLOAD_SHIFT) | CT_RELATIVE
                } else {
                    let idx = push_bounded(&mut self.big_u64, v, "big_u64")?;
                    (idx << CONST_PAYLOAD_SHIFT) | CT_RELATIVE_BIG
                }
            }
            ConstTpl::Start => (SIMPLE_START << CONST_PAYLOAD_SHIFT) | CT_SIMPLE,
            ConstTpl::Next => (SIMPLE_NEXT << CONST_PAYLOAD_SHIFT) | CT_SIMPLE,
            ConstTpl::Next2 => (SIMPLE_NEXT2 << CONST_PAYLOAD_SHIFT) | CT_SIMPLE,
            ConstTpl::CurSpace => (SIMPLE_CUR_SPACE << CONST_PAYLOAD_SHIFT) | CT_SIMPLE,
            ConstTpl::CurSpaceSize => (SIMPLE_CUR_SPACE_SIZE << CONST_PAYLOAD_SHIFT) | CT_SIMPLE,
            ConstTpl::FlowRef => (SIMPLE_FLOW_REF << CONST_PAYLOAD_SHIFT) | CT_SIMPLE,
            ConstTpl::FlowRefSize => (SIMPLE_FLOW_REF_SIZE << CONST_PAYLOAD_SHIFT) | CT_SIMPLE,
            ConstTpl::FlowDest => (SIMPLE_FLOW_DEST << CONST_PAYLOAD_SHIFT) | CT_SIMPLE,
            ConstTpl::FlowDestSize => (SIMPLE_FLOW_DEST_SIZE << CONST_PAYLOAD_SHIFT) | CT_SIMPLE,
        };
        Ok(PackedConstTpl(raw))
    }

    #[inline]
    pub(crate) fn unpack_const(&self, packed: PackedConstTpl) -> ConstTpl {
        let raw = packed.0;
        let tag = raw & CONST_TAG_MASK;
        let payload = raw >> CONST_PAYLOAD_SHIFT;
        match tag {
            CT_REAL => ConstTpl::Real(u64::from(payload)),
            CT_REAL_BIG => ConstTpl::Real(self.big_u64[payload as usize]),
            CT_HANDLE => ConstTpl::Handle {
                select: (payload & HANDLE_SEL_MASK) as u8,
                index: (payload >> HANDLE_IDX_SHIFT) & HANDLE_IDX_MASK,
                plus: u64::from(payload >> HANDLE_PLUS_SHIFT),
            },
            CT_HANDLE_BIG => {
                let h = self.big_handles[payload as usize];
                ConstTpl::Handle {
                    index: h.index,
                    select: h.select,
                    plus: h.plus,
                }
            }
            CT_SPACE_ID => ConstTpl::SpaceId(payload),
            CT_SPACE_ID_BIG => ConstTpl::SpaceId(self.big_u64[payload as usize] as u32),
            CT_RELATIVE => ConstTpl::Relative(u64::from(payload)),
            CT_RELATIVE_BIG => ConstTpl::Relative(self.big_u64[payload as usize]),
            _ => match payload {
                SIMPLE_START => ConstTpl::Start,
                SIMPLE_NEXT => ConstTpl::Next,
                SIMPLE_NEXT2 => ConstTpl::Next2,
                SIMPLE_CUR_SPACE => ConstTpl::CurSpace,
                SIMPLE_CUR_SPACE_SIZE => ConstTpl::CurSpaceSize,
                SIMPLE_FLOW_REF => ConstTpl::FlowRef,
                SIMPLE_FLOW_REF_SIZE => ConstTpl::FlowRefSize,
                SIMPLE_FLOW_DEST => ConstTpl::FlowDest,
                _ => ConstTpl::FlowDestSize,
            },
        }
    }

    #[inline]
    pub(crate) fn pack_varnode(&mut self, vn: VarnodeTpl) -> Result<PackedVarnodeTpl, SleighError> {
        Ok(PackedVarnodeTpl {
            space: self.pack_const(vn.space)?,
            offset: self.pack_const(vn.offset)?,
            size: self.pack_const(vn.size)?,
        })
    }

    #[inline]
    pub(crate) fn unpack_varnode(&self, vn: PackedVarnodeTpl) -> VarnodeTpl {
        VarnodeTpl {
            space: self.unpack_const(vn.space),
            offset: self.unpack_const(vn.offset),
            size: self.unpack_const(vn.size),
        }
    }

    #[inline]
    pub(crate) fn pack_handle(&mut self, h: HandleTpl) -> Result<PackedHandleTpl, SleighError> {
        Ok(PackedHandleTpl {
            space: self.pack_const(h.space)?,
            size: self.pack_const(h.size)?,
            ptr_space: self.pack_const(h.ptr_space)?,
            ptr_offset: self.pack_const(h.ptr_offset)?,
            ptr_size: self.pack_const(h.ptr_size)?,
            temp_space: self.pack_const(h.temp_space)?,
            temp_offset: self.pack_const(h.temp_offset)?,
        })
    }

    #[inline]
    pub(crate) fn unpack_handle(&self, h: PackedHandleTpl) -> HandleTpl {
        HandleTpl {
            space: self.unpack_const(h.space),
            size: self.unpack_const(h.size),
            ptr_space: self.unpack_const(h.ptr_space),
            ptr_offset: self.unpack_const(h.ptr_offset),
            ptr_size: self.unpack_const(h.ptr_size),
            temp_space: self.unpack_const(h.temp_space),
            temp_offset: self.unpack_const(h.temp_offset),
        }
    }

    /// Validates all internal arena indices, UTF-8 string boundaries, packed constant
    /// tags, `PatExpr` acyclicity/depth, and `DecisionNode` strictly-forward edges in
    /// strictly linear `O(N)` time, and enforces cumulative-length / non-sharing bounds
    /// across all flat pools so crafted `.gisa` v3 blobs cannot cause `O(N^2)` work or
    /// amplification on decode or hashing.
    pub(crate) fn validate(&self) -> Result<ArenaValidation, SleighError> {
        if self.strings.len() > MAX_STRINGS_BYTES as usize {
            return Err(cache_err("cached string pool exceeds limit"));
        }
        let pool_lens = [
            self.big_u64.len(),
            self.big_handles.len(),
            self.fields.len(),
            self.pat_exprs.len(),
            self.mask_words.len(),
            self.pat_blocks.len(),
            self.pat_pairs.len(),
            self.decision_children.len(),
            self.decisions.len(),
            self.varnode_tpls.len(),
            self.op_tpls.len(),
            self.handle_tpls.len(),
            self.construct_tpls.len(),
            self.named_tpls.len(),
            self.operands.len(),
            self.print_pieces.len(),
            self.context_changes.len(),
            self.constructors.len(),
            self.name_spans.len(),
            self.value_maps.len(),
            self.var_lists.len(),
        ];
        if pool_lens.iter().any(|&n| n > MAX_ARENA_ITEMS as usize) {
            return Err(cache_err("cached arena pool exceeds maximum item count"));
        }

        let is_ascii = self.strings.is_ascii();
        let big_u64_len = self.big_u64.len() as u32;
        let big_handle_len = self.big_handles.len() as u32;
        for vn in &self.varnode_tpls {
            if !valid_packed_const(vn.space.0, big_u64_len, big_handle_len, &self.big_u64)
                || !valid_packed_const(vn.offset.0, big_u64_len, big_handle_len, &self.big_u64)
                || !valid_packed_const(vn.size.0, big_u64_len, big_handle_len, &self.big_u64)
            {
                return Err(cache_err("cached VarnodeTpl has invalid PackedConstTpl"));
            }
        }
        for h in &self.handle_tpls {
            let parts = [
                h.space.0,
                h.size.0,
                h.ptr_space.0,
                h.ptr_offset.0,
                h.ptr_size.0,
                h.temp_space.0,
                h.temp_offset.0,
            ];
            if parts
                .iter()
                .any(|&raw| !valid_packed_const(raw, big_u64_len, big_handle_len, &self.big_u64))
            {
                return Err(cache_err("cached HandleTpl has invalid PackedConstTpl"));
            }
        }

        let mut used_exprs = self.validate_pat_exprs()?;
        self.validate_patterns_and_decisions()?;
        let used_str_bytes = self.validate_templates_and_ctors(is_ascii, &mut used_exprs)?;
        Ok(ArenaValidation {
            is_ascii,
            used_str_bytes,
            used_exprs,
        })
    }

    fn validate_pat_exprs(&self) -> Result<Vec<bool>, SleighError> {
        let fields_len = self.fields.len();
        let mut depths: Vec<u16> = Vec::with_capacity(self.pat_exprs.len());
        // Enforce a strict forest (in-degree <= 1) so crafted diamond DAGs like
        // `e[i] = Plus(i - 1, i - 1)` cannot cause exponential traversal in `eval_expr`
        // or `hash_pat_expr`.
        let mut used = vec![false; self.pat_exprs.len()];
        let max_depth = MAX_SLA_DEPTH as u16;
        for (idx, expr) in self.pat_exprs.iter().enumerate() {
            let d: u16 = match *expr {
                PatExpr::TokenField(fi) | PatExpr::ContextField(fi) => {
                    if (fi as usize) >= fields_len {
                        return Err(cache_err("cached PatExpr field index out of bounds"));
                    }
                    1
                }
                PatExpr::Const(_)
                | PatExpr::Start
                | PatExpr::End
                | PatExpr::Next2
                | PatExpr::Operand { .. } => 1,
                PatExpr::Minus(a) | PatExpr::Not(a) => {
                    let ai = a as usize;
                    if ai >= idx {
                        return Err(cache_err("cached PatExpr has non-backward child index"));
                    }
                    if used[ai] {
                        return Err(cache_err(
                            "cached PatExpr shares a child node (non-tree DAG)",
                        ));
                    }
                    used[ai] = true;
                    depths[ai].saturating_add(1)
                }
                PatExpr::Plus(a, b)
                | PatExpr::Sub(a, b)
                | PatExpr::Mult(a, b)
                | PatExpr::Div(a, b)
                | PatExpr::LeftShift(a, b)
                | PatExpr::RightShift(a, b)
                | PatExpr::And(a, b)
                | PatExpr::Or(a, b)
                | PatExpr::Xor(a, b) => {
                    let ai = a as usize;
                    let bi = b as usize;
                    if ai >= idx || bi >= idx {
                        return Err(cache_err("cached PatExpr has non-backward child index"));
                    }
                    if ai == bi || used[ai] || used[bi] {
                        return Err(cache_err(
                            "cached PatExpr shares a child node (non-tree DAG)",
                        ));
                    }
                    used[ai] = true;
                    used[bi] = true;
                    depths[ai].max(depths[bi]).saturating_add(1)
                }
            };
            if d > max_depth {
                return Err(cache_err("cached PatExpr exceeds maximum nesting depth"));
            }
            depths.push(d);
        }
        Ok(used)
    }

    fn validate_patterns_and_decisions(&self) -> Result<(), SleighError> {
        let masks_len = self.mask_words.len();
        let mut total_masks = 0usize;
        for pb in &self.pat_blocks {
            if !pb.masks.is_valid(masks_len) {
                return Err(cache_err("cached PatBlock mask span out of bounds"));
            }
            add_span_len(
                &mut total_masks,
                pb.masks.len(),
                masks_len,
                "cached PatBlock mask spans overlap beyond pool length",
            )?;
        }
        let blocks_len = self.pat_blocks.len();
        let mut used_blocks = vec![false; blocks_len];
        for pair in &self.pat_pairs {
            claim_opt_unique(
                pair.ctx,
                &mut used_blocks,
                "cached PatPair block index out of bounds",
                "cached PatPair shares a PatBlock index",
            )?;
            claim_opt_unique(
                pair.inst,
                &mut used_blocks,
                "cached PatPair block index out of bounds",
                "cached PatPair shares a PatBlock index",
            )?;
        }
        let pairs_len = self.pat_pairs.len();
        let children_len = self.decision_children.len();
        let dec_len = self.decisions.len();
        let max_depth = MAX_SLA_DEPTH as u16;
        let mut dec_depths = vec![1u16; dec_len];
        // Bound cumulative inspected child edges and pairs so overlapping crafted spans
        // cannot turn validation or matching into quadratic `O(N^2)` work.
        let mut total_edges = 0usize;
        let mut total_pairs = 0usize;
        for (idx, node) in self.decisions.iter().enumerate() {
            if !node.pairs.is_valid(pairs_len) {
                return Err(cache_err("cached DecisionNode pairs span out of bounds"));
            }
            add_span_len(
                &mut total_pairs,
                node.pairs.len(),
                pairs_len,
                "cached DecisionNode pair spans overlap beyond pool length",
            )?;
            if !node.children.is_valid(children_len) {
                return Err(cache_err("cached DecisionNode child slice out of bounds"));
            }
            add_span_len(
                &mut total_edges,
                node.children.len(),
                children_len,
                "cached DecisionNode child slices overlap beyond pool length",
            )?;
            let next_depth = dec_depths[idx].saturating_add(1);
            for &child in node.children.slice(&self.decision_children) {
                let ci = child as usize;
                if ci >= dec_len {
                    return Err(cache_err("cached DecisionNode child index out of bounds"));
                }
                if ci <= idx {
                    return Err(SleighError::Cache(format!(
                        "cached DecisionNode {idx} has non-forward child {child}"
                    )));
                }
                if next_depth > max_depth {
                    return Err(cache_err(
                        "cached DecisionNode exceeds maximum nesting depth",
                    ));
                }
                if next_depth > dec_depths[ci] {
                    dec_depths[ci] = next_depth;
                }
            }
        }
        Ok(())
    }

    fn validate_templates_and_ctors(
        &self,
        is_ascii: bool,
        used_exprs: &mut [bool],
    ) -> Result<usize, SleighError> {
        let vn_len = self.varnode_tpls.len();
        let mut total_vns = 0usize;
        for op in &self.op_tpls {
            if !valid_opt_idx(op.output, vn_len) || !op.inputs.is_valid(vn_len) {
                return Err(cache_err("cached OpTpl varnode reference out of bounds"));
            }
            let op_vns = op
                .inputs
                .len()
                .saturating_add(usize::from(op.output != NONE_U32));
            add_span_len(
                &mut total_vns,
                op_vns,
                vn_len,
                "cached OpTpl varnode spans overlap beyond pool length",
            )?;
        }
        let ops_len = self.op_tpls.len();
        let mut total_ops = 0usize;
        let mut used_handles = vec![false; self.handle_tpls.len()];
        for tpl in &self.construct_tpls {
            if tpl.num_labels > MAX_TPL_LABELS {
                return Err(cache_err("cached ConstructTpl label count exceeds limit"));
            }
            if !tpl.ops.is_valid(ops_len) {
                return Err(cache_err("cached ConstructTpl reference out of bounds"));
            }
            claim_opt_unique(
                tpl.result,
                &mut used_handles,
                "cached ConstructTpl reference out of bounds",
                "cached ConstructTpl shares a HandleTpl index",
            )?;
            add_span_len(
                &mut total_ops,
                tpl.ops.len(),
                ops_len,
                "cached ConstructTpl op spans overlap beyond pool length",
            )?;
        }
        let mut used_tpls = vec![false; self.construct_tpls.len()];
        for nt in &self.named_tpls {
            claim_unique(
                nt.tpl_idx,
                &mut used_tpls,
                "cached NamedTpl index out of bounds",
                "cached ConstructTpl is referenced more than once",
            )?;
        }
        let str_len = self.strings.len();
        let mut total_str_bytes = 0usize;
        for piece in &self.print_pieces {
            if piece.b != NONE_U32 {
                let span = StrSpan {
                    start: piece.a,
                    len: piece.b,
                };
                if !span.is_valid(&self.strings, is_ascii) {
                    return Err(cache_err("cached PrintPiece string span out of bounds"));
                }
                add_span_len(
                    &mut total_str_bytes,
                    span.len as usize,
                    str_len,
                    "cached string spans overlap beyond pool length",
                )?;
            }
        }
        for span in &self.name_spans {
            if !span.is_valid(&self.strings, is_ascii) {
                return Err(cache_err("cached Name symbol string span out of bounds"));
            }
            add_span_len(
                &mut total_str_bytes,
                span.len as usize,
                str_len,
                "cached string spans overlap beyond pool length",
            )?;
        }
        for ch in &self.context_changes {
            if let ContextChange::Op { expr, .. } = *ch {
                claim_unique(
                    expr,
                    used_exprs,
                    "cached ContextChange expr index out of bounds",
                    "cached PatExpr root is referenced more than once",
                )?;
            }
        }
        let operands_len = self.operands.len();
        let prints_len = self.print_pieces.len();
        let changes_len = self.context_changes.len();
        let named_len = self.named_tpls.len();
        let mut total_operands = 0usize;
        let mut total_prints = 0usize;
        let mut total_changes = 0usize;
        let mut total_named = 0usize;
        for ctor in &self.constructors {
            if !ctor.operands.is_valid(operands_len)
                || !ctor.print_pieces.is_valid(prints_len)
                || !ctor.context_changes.is_valid(changes_len)
                || !ctor.named_tpls.is_valid(named_len)
            {
                return Err(cache_err(
                    "cached Constructor span or template out of bounds",
                ));
            }
            claim_opt_unique(
                ctor.main_tpl,
                &mut used_tpls,
                "cached Constructor span or template out of bounds",
                "cached ConstructTpl is referenced more than once",
            )?;
            add_span_len(
                &mut total_operands,
                ctor.operands.len(),
                operands_len,
                "cached Constructor operand spans overlap beyond pool length",
            )?;
            add_span_len(
                &mut total_prints,
                ctor.print_pieces.len(),
                prints_len,
                "cached Constructor print_piece spans overlap beyond pool length",
            )?;
            add_span_len(
                &mut total_changes,
                ctor.context_changes.len(),
                changes_len,
                "cached Constructor context_change spans overlap beyond pool length",
            )?;
            add_span_len(
                &mut total_named,
                ctor.named_tpls.len(),
                named_len,
                "cached Constructor named_tpl spans overlap beyond pool length",
            )?;
        }
        Ok(total_str_bytes)
    }
}

#[inline]
pub(crate) fn add_span_len(
    acc: &mut usize,
    len: usize,
    cap: usize,
    msg: &'static str,
) -> Result<(), SleighError> {
    *acc = acc.saturating_add(len);
    if *acc > cap {
        return Err(cache_err(msg));
    }
    Ok(())
}

#[inline]
pub(crate) fn claim_unique(
    idx: u32,
    used: &mut [bool],
    oob_msg: &'static str,
    dup_msg: &'static str,
) -> Result<(), SleighError> {
    let Some(slot) = used.get_mut(idx as usize) else {
        return Err(cache_err(oob_msg));
    };
    if *slot {
        return Err(cache_err(dup_msg));
    }
    *slot = true;
    Ok(())
}

#[inline]
pub(crate) fn claim_opt_unique(
    idx: u32,
    used: &mut [bool],
    oob_msg: &'static str,
    dup_msg: &'static str,
) -> Result<(), SleighError> {
    if idx == NONE_U32 {
        return Ok(());
    }
    claim_unique(idx, used, oob_msg, dup_msg)
}

#[inline]
pub(crate) const fn valid_opt_idx(idx: u32, len: usize) -> bool {
    idx == NONE_U32 || (idx as usize) < len
}

#[inline]
fn valid_packed_const(raw: u32, big_u64_len: u32, big_handle_len: u32, big_u64: &[u64]) -> bool {
    if (raw & CONST_INLINE_FAST_MASK) == 0 {
        return true;
    }
    let tag = raw & CONST_TAG_MASK;
    let payload = raw >> CONST_PAYLOAD_SHIFT;
    match tag {
        CT_REAL_BIG | CT_RELATIVE_BIG => payload < big_u64_len,
        CT_HANDLE_BIG => payload < big_handle_len,
        CT_SPACE_ID_BIG => {
            payload < big_u64_len && big_u64[payload as usize] <= u64::from(u32::MAX)
        }
        CT_SIMPLE => payload <= SIMPLE_FLOW_DEST_SIZE,
        _ => false,
    }
}

#[inline]
fn cache_err(msg: &'static str) -> SleighError {
    SleighError::Cache(msg.to_string())
}

//! Safe, bounded, bulk little-endian `.gisa` v3 codec for [`CompiledSleighTables`].
//!
//! Every pool is prefixed with a `u32` element count and validated against both its
//! semantic cap and `count * RECORD_BYTES <= remaining` **before** calling
//! `Vec::with_capacity`, preventing OOM on crafted blobs while keeping decoding a
//! handful of contiguous slice-chunk copies under `#![forbid(unsafe_code)]`.

use std::fmt;
use std::marker::PhantomData;

use gndli_core::AddressSpaceId;
use serde::de::{Error as DeError, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::context::{ContextFieldDef, MAX_CONTEXT_BYTES};
use crate::error::SleighError;
use crate::model::{RegisterDef, SpaceDef};
use crate::sla_v4::CompiledSleighTables;
use crate::sla_v4::arena::{
    BigHandle, MAX_ARENA_ITEMS, MAX_STRINGS_BYTES, PackedConstTpl, PackedHandleTpl,
    PackedVarnodeTpl, PrintPiece, SlaArena, Span, StrSpan,
};
use crate::sla_v4::codec_io::{
    Cursor, REC_U32, REC_U64, put_len, put_u32, put_u32_vec, put_u32s, put_u64, words,
};
use crate::sla_v4::lut::{
    LUT_PAGE_BYTES, LUT_PAGE_LEN, LutEntry, LutPage, LutRootEntry, MAX_CTX_ENTRIES,
    MAX_STAGE2_PAGES, RootLut16Table, RootLutOffsets,
};
use crate::sla_v4::model::{
    ConstructTpl, Constructor, ContextChange, DecisionNode, FieldSpec, MAX_RAW_SPACES, MAX_SYMBOLS,
    MAX_USER_OPS, MaskWord, NamedTpl, OpTpl, OperandSym, PatBlock, PatExpr, PatPair, RawSpace,
    SlaSpec, SlaSymbol, SymbolKind,
};

const FINGERPRINT_LEN: usize = 32;
const FLAG_EXEC_ONLY: u8 = 1 << 0;
const FLAG_BIG_ENDIAN: u8 = 1 << 1;
const FLAG_HAS_ROOT_LUT: u8 = 1 << 2;
const KNOWN_TABLE_FLAGS: u8 = FLAG_EXEC_ONLY | FLAG_BIG_ENDIAN | FLAG_HAS_ROOT_LUT;

const FIELD_FLAG_SIGN: u32 = 1 << 0;
const FIELD_FLAG_BE: u32 = 1 << 1;
const FIELD_FLAGS_KNOWN: u32 = FIELD_FLAG_SIGN | FIELD_FLAG_BE;

// Fixed-width little-endian record sizes in bytes.
const REC_RAW_SPACE: usize = 8;
const REC_BIG_HANDLE: usize = 13;
const REC_FIELD: usize = 24;
const REC_PAT_EXPR: usize = 16;
const REC_MASK_WORD: usize = 8;
const REC_PAT_BLOCK: usize = 16;
const REC_PAT_PAIR: usize = 12;
const REC_DECISION: usize = 28;
const REC_VARNODE_TPL: usize = 12;
const REC_OP_TPL: usize = 16;
const REC_HANDLE_TPL: usize = 28;
const REC_CONSTRUCT_TPL: usize = 24;
const REC_NAMED_TPL: usize = 8;
const REC_PRINT_PIECE: usize = 8;
const REC_CTX_CHANGE: usize = 20;
const REC_CONSTRUCTOR: usize = 44;
const REC_STR_SPAN: usize = 8;
const REC_SYMBOL: usize = 36;
const REC_LUT_ENTRY_HDR: usize = 6;
const HEADER_FIXED_OVERHEAD: usize = 256;
const MAX_SPEC_META_BYTES: usize = 16 * 1024 * 1024;
const MAX_META_SPACES: usize = (MAX_RAW_SPACES as usize) + 1;
const MAX_META_SYMBOLS: usize = MAX_SYMBOLS as usize;
const MAX_META_USER_OPS: usize = MAX_USER_OPS as usize;
const MAX_META_PREALLOC: usize = 4_096;

// `PatExpr` wire tags.
const PE_TOKEN_FIELD: u32 = 0;
const PE_CONTEXT_FIELD: u32 = 1;
const PE_CONST: u32 = 2;
const PE_START: u32 = 3;
const PE_END: u32 = 4;
const PE_NEXT2: u32 = 5;
const PE_OPERAND: u32 = 6;
const PE_PLUS: u32 = 7;
const PE_SUB: u32 = 8;
const PE_MULT: u32 = 9;
const PE_DIV: u32 = 10;
const PE_LSHIFT: u32 = 11;
const PE_RSHIFT: u32 = 12;
const PE_AND: u32 = 13;
const PE_OR: u32 = 14;
const PE_XOR: u32 = 15;
const PE_MINUS: u32 = 16;
const PE_NOT: u32 = 17;

// `ContextChange` wire tags.
const CC_OP: u32 = 0;
const CC_COMMIT: u32 = 1;

// `SymbolKind` wire tags (low byte of word 0; `Context` packs low/high/flow in bytes 1..4).
const SYM_EMPTY: u8 = 0;
const SYM_USER_OP: u8 = 1;
const SYM_VARNODE: u8 = 2;
const SYM_CONTEXT: u8 = 3;
const SYM_VALUE: u8 = 4;
const SYM_NAME: u8 = 5;
const SYM_VALUE_MAP: u8 = 6;
const SYM_VAR_LIST: u8 = 7;
const SYM_OPERAND: u8 = 8;
const SYM_SUBTABLE: u8 = 9;
const SYM_START: u8 = 10;
const SYM_END: u8 = 11;
const SYM_NEXT2: u8 = 12;
const SYM_EPSILON: u8 = 13;

const BYTE_MASK: u32 = 0xff;
const BYTE_SHIFT_8: u32 = 8;
const BYTE_SHIFT_16: u32 = 16;
const BYTE_SHIFT_24: u32 = 24;
const U32_BITS: u32 = 32;

#[derive(Serialize)]
struct SpecMetaRef<'a> {
    spaces: &'a [SpaceDef],
    registers: &'a [RegisterDef],
    context_fields: &'a [ContextFieldDef],
    user_ops: &'a [String],
}

#[derive(Deserialize)]
struct SpecMetaOwned {
    #[serde(deserialize_with = "de_bounded_vec::<_, _, MAX_META_SPACES>")]
    spaces: Vec<SpaceDef>,
    #[serde(deserialize_with = "de_bounded_vec::<_, _, MAX_META_SYMBOLS>")]
    registers: Vec<RegisterDef>,
    #[serde(deserialize_with = "de_bounded_vec::<_, _, MAX_META_SYMBOLS>")]
    context_fields: Vec<ContextFieldDef>,
    #[serde(deserialize_with = "de_bounded_vec::<_, _, MAX_META_USER_OPS>")]
    user_ops: Vec<String>,
}

fn de_bounded_vec<'de, D, T, const MAX: usize>(deserializer: D) -> Result<Vec<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    struct BoundedVecVisitor<T, const MAX: usize>(PhantomData<T>);
    impl<'de, T: Deserialize<'de>, const MAX: usize> Visitor<'de> for BoundedVecVisitor<T, MAX> {
        type Value = Vec<T>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "a sequence of at most {MAX} elements")
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let hint = seq.size_hint().unwrap_or(0);
            if hint > MAX {
                return Err(A::Error::custom(format!(
                    "cached metadata sequence length {hint} exceeds limit {MAX}"
                )));
            }
            let mut out = Vec::with_capacity(hint.min(MAX_META_PREALLOC));
            while let Some(item) = seq.next_element()? {
                if out.len() >= MAX {
                    return Err(A::Error::custom(format!(
                        "cached metadata sequence exceeds limit {MAX}"
                    )));
                }
                out.push(item);
            }
            Ok(out)
        }
    }
    deserializer.deserialize_seq(BoundedVecVisitor::<T, MAX>(PhantomData))
}

/// Decoded [`CompiledSleighTables`] plus the remaining unconsumed slice of the cache payload.
pub(crate) struct DecodedTables<'a> {
    pub tables: CompiledSleighTables,
    pub rest: &'a [u8],
}

impl CompiledSleighTables {
    /// Estimates the flat-arena byte length of the `.gisa` v3 encoding to avoid reallocations.
    pub(crate) fn encoded_v3_size_hint(&self) -> usize {
        let a = &self.spec.arena;
        let lut_bytes = self.root_lut.as_ref().map_or(0, |lut| {
            lut.entries
                .len()
                .saturating_mul(REC_LUT_ENTRY_HDR + LUT_PAGE_BYTES)
                .saturating_add(lut.stage2.len().saturating_mul(LUT_PAGE_BYTES))
        });
        let pools = [
            [self.spec.raw_spaces.len(), REC_RAW_SPACE],
            [a.strings.len(), 1],
            [a.big_u64.len(), REC_U64],
            [a.big_handles.len(), REC_BIG_HANDLE],
            [a.fields.len(), REC_FIELD],
            [a.pat_exprs.len(), REC_PAT_EXPR],
            [a.mask_words.len(), REC_MASK_WORD],
            [a.pat_blocks.len(), REC_PAT_BLOCK],
            [a.pat_pairs.len(), REC_PAT_PAIR],
            [a.decision_children.len(), REC_U32],
            [a.decisions.len(), REC_DECISION],
            [a.varnode_tpls.len(), REC_VARNODE_TPL],
            [a.op_tpls.len(), REC_OP_TPL],
            [a.handle_tpls.len(), REC_HANDLE_TPL],
            [a.construct_tpls.len(), REC_CONSTRUCT_TPL],
            [a.named_tpls.len(), REC_NAMED_TPL],
            [a.operands.len(), REC_U32],
            [a.print_pieces.len(), REC_PRINT_PIECE],
            [a.context_changes.len(), REC_CTX_CHANGE],
            [a.constructors.len(), REC_CONSTRUCTOR],
            [a.name_spans.len(), REC_STR_SPAN],
            [a.value_maps.len(), REC_U64],
            [a.var_lists.len(), REC_U32],
            [self.spec.symbols.len(), REC_SYMBOL],
        ];
        pools
            .iter()
            .fold(HEADER_FIXED_OVERHEAD.saturating_add(lut_bytes), |acc, p| {
                acc.saturating_add(p[0].saturating_mul(p[1]))
            })
    }

    /// Appends the `.gisa` v3 flat-arena encoding of `self` directly onto `out`.
    pub(crate) fn encode_v3(&self, out: &mut Vec<u8>) -> Result<(), SleighError> {
        out.reserve(self.encoded_v3_size_hint());
        let s = &self.spec;
        out.extend_from_slice(&self.fingerprint);
        let mut flags = 0u8;
        if self.exec_only {
            flags |= FLAG_EXEC_ONLY;
        }
        if s.big_endian {
            flags |= FLAG_BIG_ENDIAN;
        }
        if self.root_lut.is_some() {
            flags |= FLAG_HAS_ROOT_LUT;
        }
        out.push(flags);

        let ctx_len_u32 = u32::try_from(s.context_len)
            .map_err(|_err| SleighError::Cache("context_len overflows u32".to_string()))?;
        put_u32(out, s.alignment);
        put_u64(out, s.unique_base);
        put_u32s(
            out,
            &[
                s.unique_mask,
                s.max_delay,
                s.num_sections,
                s.default_space_raw,
                ctx_len_u32,
                s.root_subtable_id,
            ],
        );

        put_len(out, s.raw_spaces.len(), "raw_spaces")?;
        for entry in &s.raw_spaces {
            match entry {
                Some(rs) => {
                    out.push(1);
                    out.extend_from_slice(&rs.mapped_id.0.to_le_bytes());
                    out.push(rs.addr_bytes);
                    put_u32(out, rs.wordsize);
                }
                None => out.extend_from_slice(&[0u8; REC_RAW_SPACE]),
            }
        }

        let meta = SpecMetaRef {
            spaces: &s.spaces,
            registers: &s.registers,
            context_fields: &s.context_fields,
            user_ops: &s.user_ops,
        };
        let meta_bytes = postcard::to_allocvec(&meta).map_err(|err| {
            SleighError::Cache(format!("failed to encode SlaSpec metadata: {err}"))
        })?;
        put_len(out, meta_bytes.len(), "spec_meta")?;
        out.extend_from_slice(&meta_bytes);

        encode_arena(&s.arena, out)?;
        encode_symbols(&s.symbols, out)?;
        if let Some(lut) = &self.root_lut {
            encode_root_lut(lut, out)?;
        }
        Ok(())
    }

    /// Decodes a `.gisa` v3 flat-arena [`CompiledSleighTables`] from the front of `bytes`.
    ///
    /// Callers MUST invoke [`Self::validate`] (done by `SlaV4Backend::from_tables` and the
    /// `Deserialize` impl) before using the returned tables.
    pub(crate) fn decode_v3(bytes: &[u8]) -> Result<DecodedTables<'_>, SleighError> {
        let mut cur = Cursor::new(bytes);
        let mut fingerprint = [0u8; FINGERPRINT_LEN];
        fingerprint.copy_from_slice(cur.take_bytes(FINGERPRINT_LEN, "fingerprint")?);

        let flags = cur.read_u8("table flags")?;
        if (flags & !KNOWN_TABLE_FLAGS) != 0 {
            return Err(SleighError::Cache(format!(
                "unsupported SlaV4 v3 table flags: {flags:#04x}"
            )));
        }
        let exec_only = (flags & FLAG_EXEC_ONLY) != 0;
        let big_endian = (flags & FLAG_BIG_ENDIAN) != 0;
        let has_root_lut = (flags & FLAG_HAS_ROOT_LUT) != 0;

        let alignment = cur.read_u32("alignment")?;
        let unique_base = cur.read_u64("unique_base")?;
        let unique_mask = cur.read_u32("unique_mask")?;
        let max_delay = cur.read_u32("max_delay")?;
        let num_sections = cur.read_u32("num_sections")?;
        let default_space_raw = cur.read_u32("default_space_raw")?;
        let context_len = cur.read_u32("context_len")? as usize;
        if context_len > MAX_CONTEXT_BYTES {
            return Err(SleighError::ContextTooWide {
                actual: context_len,
                max: MAX_CONTEXT_BYTES,
            });
        }
        let root_subtable_id = cur.read_u32("root_subtable_id")?;

        let raw_spaces =
            cur.try_read_table::<_, REC_RAW_SPACE>("raw_spaces", MAX_RAW_SPACES, |c| match c[0] {
                0 => Ok(None),
                1 => Ok(Some(RawSpace {
                    mapped_id: AddressSpaceId(u16::from_le_bytes([c[1], c[2]])),
                    addr_bytes: c[3],
                    wordsize: u32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                })),
                other => Err(SleighError::Cache(format!(
                    "invalid raw_space presence tag {other}"
                ))),
            })?;

        let meta_len = cur.read_u32("spec_meta len")? as usize;
        if meta_len > MAX_SPEC_META_BYTES {
            return Err(SleighError::Cache(format!(
                "cached SlaSpec metadata length {meta_len} exceeds limit {MAX_SPEC_META_BYTES}"
            )));
        }
        let meta_slice = cur.take_bytes(meta_len, "spec_meta")?;
        let (meta, meta_tail): (SpecMetaOwned, &[u8]) = postcard::take_from_bytes(meta_slice)
            .map_err(|err| {
                SleighError::Cache(format!("failed to decode SlaSpec metadata: {err}"))
            })?;
        if !meta_tail.is_empty() {
            return Err(SleighError::Cache(
                "trailing bytes inside SlaSpec metadata section".to_string(),
            ));
        }

        let arena = decode_arena(&mut cur)?;
        let symbols = decode_symbols(&mut cur)?;
        let root_lut = if has_root_lut {
            Some(decode_root_lut(&mut cur)?)
        } else {
            None
        };

        let spec = SlaSpec {
            big_endian,
            alignment,
            unique_base,
            unique_mask,
            max_delay,
            num_sections,
            raw_spaces,
            spaces: meta.spaces,
            default_space_raw,
            registers: meta.registers,
            context_fields: meta.context_fields,
            context_len,
            user_ops: meta.user_ops,
            symbols,
            arena,
            root_subtable_id,
        };
        Ok(DecodedTables {
            tables: CompiledSleighTables {
                fingerprint,
                exec_only,
                spec,
                root_lut,
            },
            rest: cur.remaining_slice(),
        })
    }
}

impl Serialize for CompiledSleighTables {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut buf = Vec::new();
        self.encode_v3(&mut buf)
            .map_err(serde::ser::Error::custom)?;
        serializer.serialize_bytes(&buf)
    }
}

impl<'de> Deserialize<'de> for CompiledSleighTables {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct TablesVisitor;
        impl Visitor<'_> for TablesVisitor {
            type Value = CompiledSleighTables;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a .gisa v3 encoded CompiledSleighTables byte slice")
            }

            fn visit_bytes<E: DeError>(self, v: &[u8]) -> Result<Self::Value, E> {
                let decoded = CompiledSleighTables::decode_v3(v).map_err(E::custom)?;
                if !decoded.rest.is_empty() {
                    return Err(E::custom("trailing bytes in CompiledSleighTables payload"));
                }
                decoded.tables.validate().map_err(E::custom)?;
                Ok(decoded.tables)
            }
        }
        deserializer.deserialize_bytes(TablesVisitor)
    }
}

fn encode_arena(a: &SlaArena, out: &mut Vec<u8>) -> Result<(), SleighError> {
    put_len(out, a.strings.len(), "strings")?;
    out.extend_from_slice(a.strings.as_bytes());

    put_len(out, a.big_u64.len(), "big_u64")?;
    for &v in &a.big_u64 {
        put_u64(out, v);
    }

    put_len(out, a.big_handles.len(), "big_handles")?;
    for h in &a.big_handles {
        put_u64(out, h.plus);
        put_u32(out, h.index);
        out.push(h.select);
    }

    put_len(out, a.fields.len(), "fields")?;
    for f in &a.fields {
        let flags = (if f.sign_bit { FIELD_FLAG_SIGN } else { 0 })
            | (if f.big_endian { FIELD_FLAG_BE } else { 0 });
        put_u32s(
            out,
            &[
                f.start_bit,
                f.end_bit,
                f.start_byte,
                f.end_byte,
                f.shift,
                flags,
            ],
        );
    }

    put_len(out, a.pat_exprs.len(), "pat_exprs")?;
    for expr in &a.pat_exprs {
        let w = match *expr {
            PatExpr::TokenField(fi) => [PE_TOKEN_FIELD, fi, 0, 0],
            PatExpr::ContextField(fi) => [PE_CONTEXT_FIELD, fi, 0, 0],
            PatExpr::Const(v) => {
                let u = v as u64;
                [PE_CONST, u as u32, (u >> U32_BITS) as u32, 0]
            }
            PatExpr::Start => [PE_START, 0, 0, 0],
            PatExpr::End => [PE_END, 0, 0, 0],
            PatExpr::Next2 => [PE_NEXT2, 0, 0, 0],
            PatExpr::Operand {
                index,
                table_id,
                ctor_idx,
            } => [PE_OPERAND, index, table_id, ctor_idx],
            PatExpr::Plus(x, y) => [PE_PLUS, x, y, 0],
            PatExpr::Sub(x, y) => [PE_SUB, x, y, 0],
            PatExpr::Mult(x, y) => [PE_MULT, x, y, 0],
            PatExpr::Div(x, y) => [PE_DIV, x, y, 0],
            PatExpr::LeftShift(x, y) => [PE_LSHIFT, x, y, 0],
            PatExpr::RightShift(x, y) => [PE_RSHIFT, x, y, 0],
            PatExpr::And(x, y) => [PE_AND, x, y, 0],
            PatExpr::Or(x, y) => [PE_OR, x, y, 0],
            PatExpr::Xor(x, y) => [PE_XOR, x, y, 0],
            PatExpr::Minus(x) => [PE_MINUS, x, 0, 0],
            PatExpr::Not(x) => [PE_NOT, x, 0, 0],
        };
        put_u32s(out, &w);
    }

    put_len(out, a.mask_words.len(), "mask_words")?;
    for mw in &a.mask_words {
        put_u32s(out, &[mw.mask, mw.val]);
    }

    put_len(out, a.pat_blocks.len(), "pat_blocks")?;
    for pb in &a.pat_blocks {
        put_u32s(out, &[pb.offset, pb.nonzero, pb.masks.start, pb.masks.len]);
    }

    put_len(out, a.pat_pairs.len(), "pat_pairs")?;
    for pp in &a.pat_pairs {
        put_u32s(out, &[pp.ctx, pp.inst, pp.ctor_idx]);
    }

    put_u32_vec(out, &a.decision_children, "decision_children")?;

    put_len(out, a.decisions.len(), "decisions")?;
    for d in &a.decisions {
        put_u32s(
            out,
            &[
                d.start_bit,
                d.size,
                d.pairs.start,
                d.pairs.len,
                d.children.start,
                d.children.len,
                u32::from(d.context_decision),
            ],
        );
    }

    put_len(out, a.varnode_tpls.len(), "varnode_tpls")?;
    for vn in &a.varnode_tpls {
        put_u32s(out, &[vn.space.0, vn.offset.0, vn.size.0]);
    }

    put_len(out, a.op_tpls.len(), "op_tpls")?;
    for op in &a.op_tpls {
        put_u32s(out, &[op.code, op.output, op.inputs.start, op.inputs.len]);
    }

    put_len(out, a.handle_tpls.len(), "handle_tpls")?;
    for h in &a.handle_tpls {
        put_u32s(
            out,
            &[
                h.space.0,
                h.size.0,
                h.ptr_space.0,
                h.ptr_offset.0,
                h.ptr_size.0,
                h.temp_space.0,
                h.temp_offset.0,
            ],
        );
    }

    put_len(out, a.construct_tpls.len(), "construct_tpls")?;
    for t in &a.construct_tpls {
        put_u32s(
            out,
            &[
                t.delay_slot,
                t.num_labels,
                t.section_id as u32,
                t.result,
                t.ops.start,
                t.ops.len,
            ],
        );
    }

    put_len(out, a.named_tpls.len(), "named_tpls")?;
    for nt in &a.named_tpls {
        put_u32s(out, &[nt.section_id, nt.tpl_idx]);
    }

    put_u32_vec(out, &a.operands, "operands")?;

    put_len(out, a.print_pieces.len(), "print_pieces")?;
    for p in &a.print_pieces {
        put_u32s(out, &[p.a, p.b]);
    }

    put_len(out, a.context_changes.len(), "context_changes")?;
    for ch in &a.context_changes {
        let w = match *ch {
            ContextChange::Op {
                word_idx,
                shift,
                mask,
                expr,
            } => [CC_OP, word_idx, shift, mask, expr],
            ContextChange::Commit {
                sym_id,
                word_idx,
                mask,
            } => [CC_COMMIT, sym_id, word_idx, mask, 0],
        };
        put_u32s(out, &w);
    }

    put_len(out, a.constructors.len(), "constructors")?;
    for c in &a.constructors {
        put_u32s(
            out,
            &[
                c.operands.start,
                c.operands.len,
                c.print_pieces.start,
                c.print_pieces.len,
                c.context_changes.start,
                c.context_changes.len,
                c.named_tpls.start,
                c.named_tpls.len,
                c.first_whitespace as u32,
                c.min_len,
                c.main_tpl,
            ],
        );
    }

    put_len(out, a.name_spans.len(), "name_spans")?;
    for sp in &a.name_spans {
        put_u32s(out, &[sp.start, sp.len]);
    }

    put_len(out, a.value_maps.len(), "value_maps")?;
    for &v in &a.value_maps {
        put_u64(out, v as u64);
    }

    put_u32_vec(out, &a.var_lists, "var_lists")?;
    Ok(())
}

fn encode_symbols(symbols: &[SlaSymbol], out: &mut Vec<u8>) -> Result<(), SleighError> {
    put_len(out, symbols.len(), "symbols")?;
    for sym in symbols {
        let p = match sym.kind {
            SymbolKind::Empty => [u32::from(SYM_EMPTY), 0, 0, 0, 0, 0],
            SymbolKind::UserOp => [u32::from(SYM_USER_OP), 0, 0, 0, 0, 0],
            SymbolKind::Varnode {
                raw_space,
                offset,
                size,
            } => [
                u32::from(SYM_VARNODE),
                raw_space,
                offset as u32,
                (offset >> U32_BITS) as u32,
                size,
                0,
            ],
            SymbolKind::Context {
                varnode_id,
                low,
                high,
                flow,
                field_idx,
            } => {
                let hdr = u32::from(SYM_CONTEXT)
                    | (u32::from(low) << BYTE_SHIFT_8)
                    | (u32::from(high) << BYTE_SHIFT_16)
                    | (u32::from(flow) << BYTE_SHIFT_24);
                [hdr, varnode_id, field_idx, 0, 0, 0]
            }
            SymbolKind::Value { expr } => [u32::from(SYM_VALUE), expr, 0, 0, 0, 0],
            SymbolKind::Name { expr, names } => {
                [u32::from(SYM_NAME), expr, names.start, names.len, 0, 0]
            }
            SymbolKind::ValueMap { expr, values } => [
                u32::from(SYM_VALUE_MAP),
                expr,
                values.start,
                values.len,
                0,
                0,
            ],
            SymbolKind::VarList { expr, varnode_ids } => [
                u32::from(SYM_VAR_LIST),
                expr,
                varnode_ids.start,
                varnode_ids.len,
                0,
                0,
            ],
            SymbolKind::Operand(op) => [
                u32::from(SYM_OPERAND),
                op.rel_offset as u32,
                op.offset_base as u32,
                op.min_len,
                op.subsym_id,
                op.def_expr,
            ],
            SymbolKind::Subtable {
                constructors,
                decision,
            } => [
                u32::from(SYM_SUBTABLE),
                constructors.start,
                constructors.len,
                decision,
                0,
                0,
            ],
            SymbolKind::Start => [u32::from(SYM_START), 0, 0, 0, 0, 0],
            SymbolKind::End => [u32::from(SYM_END), 0, 0, 0, 0, 0],
            SymbolKind::Next2 => [u32::from(SYM_NEXT2), 0, 0, 0, 0, 0],
            SymbolKind::Epsilon => [u32::from(SYM_EPSILON), 0, 0, 0, 0, 0],
        };
        put_u32s(
            out,
            &[
                p[0],
                sym.name.start,
                sym.name.len,
                sym.scope,
                p[1],
                p[2],
                p[3],
                p[4],
                p[5],
            ],
        );
    }
    Ok(())
}

fn encode_lut_page(entries: &[LutEntry; LUT_PAGE_LEN], out: &mut Vec<u8>) {
    for &e in entries {
        put_u32(out, e.raw());
    }
}

fn encode_root_lut(lut: &RootLut16Table, out: &mut Vec<u8>) -> Result<(), SleighError> {
    put_u32(out, lut.root_node);
    put_len(out, lut.entries.len(), "root_lut.entries")?;
    for entry in &lut.entries {
        put_u32(out, entry.node_idx);
        out.push(entry.offsets.b0_off);
        out.push(entry.offsets.b1_off);
        encode_lut_page(&entry.stage1, out);
    }
    put_len(out, lut.stage2.len(), "root_lut.stage2")?;
    for page in &lut.stage2 {
        encode_lut_page(&page.0, out);
    }
    Ok(())
}

fn decode_arena(cur: &mut Cursor<'_>) -> Result<SlaArena, SleighError> {
    let str_len = cur.read_u32("strings len")?;
    if str_len > MAX_STRINGS_BYTES {
        return Err(SleighError::Cache(format!(
            "cached string pool length {str_len} exceeds limit {MAX_STRINGS_BYTES}"
        )));
    }
    let str_bytes = cur.take_bytes(str_len as usize, "strings")?;
    let strings = std::str::from_utf8(str_bytes)
        .map_err(|err| SleighError::Cache(format!("invalid UTF-8 in cached string pool: {err}")))?
        .to_string();

    let big_u64 =
        cur.read_table::<_, REC_U64>("big_u64", MAX_ARENA_ITEMS, |c| u64::from_le_bytes(*c))?;
    let big_handles =
        cur.read_table::<_, REC_BIG_HANDLE>("big_handles", MAX_ARENA_ITEMS, |c| BigHandle {
            plus: u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]),
            index: u32::from_le_bytes([c[8], c[9], c[10], c[11]]),
            select: c[12],
        })?;
    let fields = cur.try_read_table::<_, REC_FIELD>("fields", MAX_ARENA_ITEMS, |c| {
        let w = words::<6>(c);
        if (w[5] & !FIELD_FLAGS_KNOWN) != 0 {
            return Err(SleighError::Cache(format!(
                "invalid FieldSpec flags {:#x}",
                w[5]
            )));
        }
        Ok(FieldSpec {
            start_bit: w[0],
            end_bit: w[1],
            start_byte: w[2],
            end_byte: w[3],
            shift: w[4],
            sign_bit: (w[5] & FIELD_FLAG_SIGN) != 0,
            big_endian: (w[5] & FIELD_FLAG_BE) != 0,
        })
    })?;
    let pat_exprs = cur.try_read_table::<_, REC_PAT_EXPR>("pat_exprs", MAX_ARENA_ITEMS, |c| {
        let w = words::<4>(c);
        let expr = match w[0] {
            PE_TOKEN_FIELD => PatExpr::TokenField(w[1]),
            PE_CONTEXT_FIELD => PatExpr::ContextField(w[1]),
            PE_CONST => PatExpr::Const((u64::from(w[1]) | (u64::from(w[2]) << U32_BITS)) as i64),
            PE_START => PatExpr::Start,
            PE_END => PatExpr::End,
            PE_NEXT2 => PatExpr::Next2,
            PE_OPERAND => PatExpr::Operand {
                index: w[1],
                table_id: w[2],
                ctor_idx: w[3],
            },
            PE_PLUS => PatExpr::Plus(w[1], w[2]),
            PE_SUB => PatExpr::Sub(w[1], w[2]),
            PE_MULT => PatExpr::Mult(w[1], w[2]),
            PE_DIV => PatExpr::Div(w[1], w[2]),
            PE_LSHIFT => PatExpr::LeftShift(w[1], w[2]),
            PE_RSHIFT => PatExpr::RightShift(w[1], w[2]),
            PE_AND => PatExpr::And(w[1], w[2]),
            PE_OR => PatExpr::Or(w[1], w[2]),
            PE_XOR => PatExpr::Xor(w[1], w[2]),
            PE_MINUS => PatExpr::Minus(w[1]),
            PE_NOT => PatExpr::Not(w[1]),
            other => return Err(SleighError::Cache(format!("invalid PatExpr tag {other}"))),
        };
        Ok(expr)
    })?;
    let mask_words = cur.read_table::<_, REC_MASK_WORD>("mask_words", MAX_ARENA_ITEMS, |c| {
        let w = words::<2>(c);
        MaskWord {
            mask: w[0],
            val: w[1],
        }
    })?;
    let pat_blocks = cur.read_table::<_, REC_PAT_BLOCK>("pat_blocks", MAX_ARENA_ITEMS, |c| {
        let w = words::<4>(c);
        PatBlock {
            offset: w[0],
            nonzero: w[1],
            masks: mk_span(w[2], w[3]),
        }
    })?;
    let pat_pairs = cur.read_table::<_, REC_PAT_PAIR>("pat_pairs", MAX_ARENA_ITEMS, |c| {
        let w = words::<3>(c);
        PatPair {
            ctx: w[0],
            inst: w[1],
            ctor_idx: w[2],
        }
    })?;
    let decision_children = cur.read_u32_vec("decision_children", MAX_ARENA_ITEMS)?;
    let decisions = cur.try_read_table::<_, REC_DECISION>("decisions", MAX_ARENA_ITEMS, |c| {
        let w = words::<7>(c);
        if w[6] > 1 {
            return Err(SleighError::Cache(format!(
                "invalid DecisionNode context_decision flag {}",
                w[6]
            )));
        }
        Ok(DecisionNode {
            start_bit: w[0],
            size: w[1],
            pairs: mk_span(w[2], w[3]),
            children: mk_span(w[4], w[5]),
            context_decision: w[6] != 0,
        })
    })?;
    let varnode_tpls =
        cur.read_table::<_, REC_VARNODE_TPL>("varnode_tpls", MAX_ARENA_ITEMS, |c| {
            let w = words::<3>(c);
            PackedVarnodeTpl {
                space: PackedConstTpl(w[0]),
                offset: PackedConstTpl(w[1]),
                size: PackedConstTpl(w[2]),
            }
        })?;
    let op_tpls = cur.read_table::<_, REC_OP_TPL>("op_tpls", MAX_ARENA_ITEMS, |c| {
        let w = words::<4>(c);
        OpTpl {
            code: w[0],
            output: w[1],
            inputs: mk_span(w[2], w[3]),
        }
    })?;
    let handle_tpls = cur.read_table::<_, REC_HANDLE_TPL>("handle_tpls", MAX_ARENA_ITEMS, |c| {
        let w = words::<7>(c);
        PackedHandleTpl {
            space: PackedConstTpl(w[0]),
            size: PackedConstTpl(w[1]),
            ptr_space: PackedConstTpl(w[2]),
            ptr_offset: PackedConstTpl(w[3]),
            ptr_size: PackedConstTpl(w[4]),
            temp_space: PackedConstTpl(w[5]),
            temp_offset: PackedConstTpl(w[6]),
        }
    })?;
    let construct_tpls =
        cur.read_table::<_, REC_CONSTRUCT_TPL>("construct_tpls", MAX_ARENA_ITEMS, |c| {
            let w = words::<6>(c);
            ConstructTpl {
                delay_slot: w[0],
                num_labels: w[1],
                section_id: w[2] as i32,
                result: w[3],
                ops: mk_span(w[4], w[5]),
            }
        })?;
    let named_tpls = cur.read_table::<_, REC_NAMED_TPL>("named_tpls", MAX_ARENA_ITEMS, |c| {
        let w = words::<2>(c);
        NamedTpl {
            section_id: w[0],
            tpl_idx: w[1],
        }
    })?;
    let operands = cur.read_u32_vec("operands", MAX_ARENA_ITEMS)?;
    let print_pieces =
        cur.read_table::<_, REC_PRINT_PIECE>("print_pieces", MAX_ARENA_ITEMS, |c| {
            let w = words::<2>(c);
            PrintPiece { a: w[0], b: w[1] }
        })?;
    let context_changes =
        cur.try_read_table::<_, REC_CTX_CHANGE>("context_changes", MAX_ARENA_ITEMS, |c| {
            let w = words::<5>(c);
            match w[0] {
                CC_OP => Ok(ContextChange::Op {
                    word_idx: w[1],
                    shift: w[2],
                    mask: w[3],
                    expr: w[4],
                }),
                CC_COMMIT => Ok(ContextChange::Commit {
                    sym_id: w[1],
                    word_idx: w[2],
                    mask: w[3],
                }),
                other => Err(SleighError::Cache(format!(
                    "invalid ContextChange tag {other}"
                ))),
            }
        })?;
    let constructors =
        cur.read_table::<_, REC_CONSTRUCTOR>("constructors", MAX_ARENA_ITEMS, |c| {
            let w = words::<11>(c);
            Constructor {
                operands: mk_span(w[0], w[1]),
                print_pieces: mk_span(w[2], w[3]),
                context_changes: mk_span(w[4], w[5]),
                named_tpls: mk_span(w[6], w[7]),
                first_whitespace: w[8] as i32,
                min_len: w[9],
                main_tpl: w[10],
            }
        })?;
    let name_spans = cur.read_table::<_, REC_STR_SPAN>("name_spans", MAX_ARENA_ITEMS, |c| {
        let w = words::<2>(c);
        mk_str_span(w[0], w[1])
    })?;
    let value_maps =
        cur.read_table::<_, REC_U64>("value_maps", MAX_ARENA_ITEMS, |c| i64::from_le_bytes(*c))?;
    let var_lists = cur.read_u32_vec("var_lists", MAX_ARENA_ITEMS)?;

    Ok(SlaArena {
        strings,
        big_u64,
        big_handles,
        fields,
        pat_exprs,
        mask_words,
        pat_blocks,
        pat_pairs,
        decision_children,
        decisions,
        varnode_tpls,
        op_tpls,
        handle_tpls,
        construct_tpls,
        named_tpls,
        operands,
        print_pieces,
        context_changes,
        constructors,
        name_spans,
        value_maps,
        var_lists,
    })
}

fn decode_symbols(cur: &mut Cursor<'_>) -> Result<Vec<SlaSymbol>, SleighError> {
    cur.try_read_table::<_, REC_SYMBOL>("symbols", MAX_SYMBOLS, |c| {
        let w = words::<9>(c);
        let tag = (w[0] & BYTE_MASK) as u8;
        if tag != SYM_CONTEXT && (w[0] >> BYTE_SHIFT_8) != 0 {
            return Err(SleighError::Cache(format!(
                "non-zero reserved header bits in SymbolKind word {:#010x}",
                w[0]
            )));
        }
        let name = mk_str_span(w[1], w[2]);
        let scope = w[3];
        let kind = match tag {
            SYM_EMPTY => SymbolKind::Empty,
            SYM_USER_OP => SymbolKind::UserOp,
            SYM_VARNODE => SymbolKind::Varnode {
                raw_space: w[4],
                offset: u64::from(w[5]) | (u64::from(w[6]) << U32_BITS),
                size: w[7],
            },
            SYM_CONTEXT => {
                let flow_byte = ((w[0] >> BYTE_SHIFT_24) & BYTE_MASK) as u8;
                if flow_byte > 1 {
                    return Err(SleighError::Cache(format!(
                        "invalid Context symbol flow flag {flow_byte}"
                    )));
                }
                SymbolKind::Context {
                    varnode_id: w[4],
                    low: ((w[0] >> BYTE_SHIFT_8) & BYTE_MASK) as u8,
                    high: ((w[0] >> BYTE_SHIFT_16) & BYTE_MASK) as u8,
                    flow: flow_byte != 0,
                    field_idx: w[5],
                }
            }
            SYM_VALUE => SymbolKind::Value { expr: w[4] },
            SYM_NAME => SymbolKind::Name {
                expr: w[4],
                names: mk_span(w[5], w[6]),
            },
            SYM_VALUE_MAP => SymbolKind::ValueMap {
                expr: w[4],
                values: mk_span(w[5], w[6]),
            },
            SYM_VAR_LIST => SymbolKind::VarList {
                expr: w[4],
                varnode_ids: mk_span(w[5], w[6]),
            },
            SYM_OPERAND => SymbolKind::Operand(OperandSym {
                rel_offset: w[4] as i32,
                offset_base: w[5] as i32,
                min_len: w[6],
                subsym_id: w[7],
                def_expr: w[8],
            }),
            SYM_SUBTABLE => SymbolKind::Subtable {
                constructors: mk_span(w[4], w[5]),
                decision: w[6],
            },
            SYM_START => SymbolKind::Start,
            SYM_END => SymbolKind::End,
            SYM_NEXT2 => SymbolKind::Next2,
            SYM_EPSILON => SymbolKind::Epsilon,
            other => {
                return Err(SleighError::Cache(format!(
                    "invalid SymbolKind tag {other}"
                )));
            }
        };
        Ok(SlaSymbol { name, scope, kind })
    })
}

#[inline]
fn decode_lut_page_bytes(raw: &[u8]) -> [LutEntry; LUT_PAGE_LEN] {
    let (chunks, rem) = raw.as_chunks::<REC_U32>();
    debug_assert!(rem.is_empty() && chunks.len() == LUT_PAGE_LEN);
    let mut out = [LutEntry::NO_MATCH; LUT_PAGE_LEN];
    for (slot, c) in out.iter_mut().zip(chunks.iter()) {
        *slot = LutEntry::from_raw(u32::from_le_bytes(*c));
    }
    out
}

fn decode_root_lut(cur: &mut Cursor<'_>) -> Result<RootLut16Table, SleighError> {
    let root_node = cur.read_u32("root_lut.root_node")?;
    let entry_count = cur.read_u32("root_lut.entries len")? as usize;
    if entry_count > MAX_CTX_ENTRIES {
        return Err(SleighError::Cache(
            "cached RootLut16Table exceeds configured capacity".to_string(),
        ));
    }
    let entry_stride = REC_LUT_ENTRY_HDR + LUT_PAGE_BYTES;
    let entries_total = entry_count
        .checked_mul(entry_stride)
        .ok_or_else(|| SleighError::Cache("root_lut.entries length overflow".to_string()))?;
    let entries_raw = cur.take_bytes(entries_total, "root_lut.entries")?;
    let mut entries = Vec::with_capacity(entry_count);
    for rec in entries_raw.chunks_exact(entry_stride) {
        let node_idx = u32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]);
        let offsets = RootLutOffsets {
            b0_off: rec[4],
            b1_off: rec[5],
        };
        entries.push(LutRootEntry {
            node_idx,
            offsets,
            stage1: decode_lut_page_bytes(&rec[REC_LUT_ENTRY_HDR..]),
        });
    }

    let stage2_count = cur.read_u32("root_lut.stage2 len")? as usize;
    if stage2_count > MAX_STAGE2_PAGES {
        return Err(SleighError::Cache(
            "cached RootLut16Table exceeds configured capacity".to_string(),
        ));
    }
    let stage2_total = stage2_count
        .checked_mul(LUT_PAGE_BYTES)
        .ok_or_else(|| SleighError::Cache("root_lut.stage2 length overflow".to_string()))?;
    let stage2_raw = cur.take_bytes(stage2_total, "root_lut.stage2")?;
    let (stage2_pages, stage2_rem) = stage2_raw.as_chunks::<LUT_PAGE_BYTES>();
    debug_assert!(stage2_rem.is_empty());
    let stage2 = stage2_pages
        .iter()
        .map(|page| LutPage(decode_lut_page_bytes(page)))
        .collect();

    Ok(RootLut16Table {
        root_node,
        entries,
        stage2,
    })
}

#[inline]
const fn mk_str_span(start: u32, len: u32) -> StrSpan {
    StrSpan { start, len }
}

#[inline]
const fn mk_span(start: u32, len: u32) -> Span {
    Span { start, len }
}

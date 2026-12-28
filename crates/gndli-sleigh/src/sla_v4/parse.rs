//! Streaming `PackedReader` parsers for `.sla` v4 symbol-table and template elements.

use crate::error::SleighError;
use crate::sla_v4::arena::{
    NONE_U32, PackedConstTpl, PackedHandleTpl, PackedVarnodeTpl, PrintPiece, SlaArena, StrSpan,
    extend_bounded, push_bounded, span_since,
};
use crate::sla_v4::decode::{
    ATTR_BASE, ATTR_BIGENDIAN, ATTR_CODE, ATTR_CONTEXT, ATTR_CT, ATTR_DELAY, ATTR_ENDBIT,
    ATTR_ENDBYTE, ATTR_FIRST, ATTR_FLOW, ATTR_HIGH, ATTR_I, ATTR_ID, ATTR_INDEX, ATTR_LABELS,
    ATTR_LENGTH, ATTR_LOW, ATTR_MASK, ATTR_MINLEN, ATTR_NAME, ATTR_NONZERO, ATTR_NUMBER,
    ATTR_NUMCT, ATTR_OFF, ATTR_PARENT, ATTR_PHYSICAL, ATTR_PIECE, ATTR_PLUS, ATTR_S, ATTR_SCOPE,
    ATTR_SECTION, ATTR_SHIFT, ATTR_SIGNBIT, ATTR_SIZE, ATTR_SPACE, ATTR_STARTBIT, ATTR_STARTBYTE,
    ATTR_SUBSYM, ATTR_SYMBOLSIZE, ATTR_TABLE, ATTR_VAL, ATTR_VARNODE, ATTR_WORDSIZE, ELEM_AND_EXP,
    ELEM_COMBINE_PAT, ELEM_COMMIT, ELEM_CONST_CURSPACE, ELEM_CONST_CURSPACE_SIZE,
    ELEM_CONST_FLOWDEST, ELEM_CONST_FLOWDEST_SIZE, ELEM_CONST_FLOWREF, ELEM_CONST_FLOWREF_SIZE,
    ELEM_CONST_HANDLE, ELEM_CONST_NEXT, ELEM_CONST_NEXT2, ELEM_CONST_REAL, ELEM_CONST_RELATIVE,
    ELEM_CONST_SPACEID, ELEM_CONST_START, ELEM_CONSTRUCT_TPL, ELEM_CONSTRUCTOR, ELEM_CONTEXT_OP,
    ELEM_CONTEXT_PAT, ELEM_CONTEXT_SYM, ELEM_CONTEXT_SYM_HEAD, ELEM_CONTEXTFIELD, ELEM_DECISION,
    ELEM_DIV_EXP, ELEM_END_EXP, ELEM_END_SYM, ELEM_END_SYM_HEAD, ELEM_EPSILON_SYM,
    ELEM_EPSILON_SYM_HEAD, ELEM_HANDLE_TPL, ELEM_INSTRUCT_PAT, ELEM_INTB, ELEM_LSHIFT_EXP,
    ELEM_MASK_WORD, ELEM_MINUS_EXP, ELEM_MULT_EXP, ELEM_NAME_SYM, ELEM_NAME_SYM_HEAD, ELEM_NAMETAB,
    ELEM_NEXT2_EXP, ELEM_NEXT2_SYM, ELEM_NEXT2_SYM_HEAD, ELEM_NOT_EXP, ELEM_NULL, ELEM_OP_TPL,
    ELEM_OPER, ELEM_OPERAND_EXP, ELEM_OPERAND_SYM, ELEM_OPERAND_SYM_HEAD, ELEM_OPPRINT,
    ELEM_OR_EXP, ELEM_OR_PAT, ELEM_PAIR, ELEM_PAT_BLOCK, ELEM_PLUS_EXP, ELEM_PRINT,
    ELEM_RSHIFT_EXP, ELEM_SCOPE, ELEM_START_EXP, ELEM_START_SYM, ELEM_START_SYM_HEAD, ELEM_SUB_EXP,
    ELEM_SUBTABLE_SYM, ELEM_SUBTABLE_SYM_HEAD, ELEM_SYMBOL_TABLE, ELEM_TOKENFIELD, ELEM_USEROP,
    ELEM_USEROP_HEAD, ELEM_VALUE_SYM, ELEM_VALUE_SYM_HEAD, ELEM_VALUEMAP_SYM,
    ELEM_VALUEMAP_SYM_HEAD, ELEM_VALUETAB, ELEM_VAR, ELEM_VARLIST_SYM, ELEM_VARLIST_SYM_HEAD,
    ELEM_VARNODE_SYM, ELEM_VARNODE_SYM_HEAD, ELEM_VARNODE_TPL, ELEM_XOR_EXP, PackedReader,
};
use crate::sla_v4::model::{
    ConstTpl, ConstructTpl, Constructor, ContextChange, DecisionNode, FieldSpec,
    MAX_SUBTABLE_CTORS, MAX_SYMBOLS, MAX_TPL_LABELS, MAX_USER_OPS, MaskWord, NamedTpl, OpTpl,
    OperandSym, PatBlock, PatExpr, PatPair, SlaSymbol, SymbolKind,
};

pub(crate) struct RawSpaceDraft {
    pub elem_id: u16,
    pub index: u32,
    pub name: String,
    pub size: u32,
    pub wordsize: u32,
    pub delay: u32,
    pub big_endian: bool,
    pub physical: bool,
}

pub(crate) fn parse_space(
    r: &mut PackedReader<'_>,
    elem_id: u16,
) -> Result<RawSpaceDraft, SleighError> {
    r.expect_element(elem_id)?;
    let mut draft = RawSpaceDraft {
        elem_id,
        index: 0,
        name: String::new(),
        size: 0,
        wordsize: 1,
        delay: 0,
        big_endian: false,
        physical: true,
    };
    while let Some((aid, val)) = r.next_attr()? {
        match aid {
            ATTR_INDEX => draft.index = val.as_u32()?,
            ATTR_NAME => draft.name = val.as_str()?.to_string(),
            ATTR_SIZE => draft.size = val.as_u32()?,
            ATTR_WORDSIZE => draft.wordsize = val.as_u32()?,
            ATTR_DELAY => draft.delay = val.as_u32()?,
            ATTR_BIGENDIAN => draft.big_endian = val.as_bool()?,
            ATTR_PHYSICAL => draft.physical = val.as_bool()?,
            _ => {}
        }
    }
    r.close_element(elem_id)?;
    Ok(draft)
}

const MAX_PREALLOC_SYMBOLS: usize = 65_536;
const MIN_BYTES_PER_SYMBOL_HINT: usize = 4;

#[derive(Default)]
struct DecisionScratch {
    children: Vec<u32>,
    pairs: Vec<PatPair>,
}

fn ensure_symbol(
    symbols: &mut Vec<SlaSymbol>,
    id: u32,
    stream_limit: usize,
) -> Result<&mut SlaSymbol, SleighError> {
    if id >= MAX_SYMBOLS || (id as usize) >= stream_limit {
        return Err(SleighError::SlaFormat(format!(
            "symbol id {id} exceeds safe table bound"
        )));
    }
    let idx = id as usize;
    if symbols.len() <= idx {
        symbols.resize_with(idx + 1, SlaSymbol::default);
    }
    Ok(&mut symbols[idx])
}

pub(crate) fn parse_symbol_table(
    r: &mut PackedReader<'_>,
    symbols: &mut Vec<SlaSymbol>,
    arena: &mut SlaArena,
    user_ops: &mut Vec<(u32, String)>,
    exec_only: bool,
) -> Result<(), SleighError> {
    r.expect_element(ELEM_SYMBOL_TABLE)?;
    let stream_limit = r.total_len().max(64).min(MAX_SYMBOLS as usize);
    while let Some((aid, val)) = r.next_attr()? {
        if aid == ATTR_SYMBOLSIZE {
            let declared = val.as_u32()?;
            if declared > MAX_SYMBOLS {
                return Err(SleighError::SlaFormat(format!(
                    "symbol table size {declared} exceeds limit {MAX_SYMBOLS}"
                )));
            }
            let hint = (declared as usize)
                .min(r.remaining() / MIN_BYTES_PER_SYMBOL_HINT)
                .min(MAX_PREALLOC_SYMBOLS);
            if symbols.capacity() < hint {
                symbols.reserve(hint - symbols.len());
            }
        }
    }
    let mut dec_scratch = DecisionScratch::default();

    while let Some(child) = r.peek_element()? {
        match child {
            ELEM_SCOPE => {
                let _o = r.open_element()?;
                r.skip_element_body(ELEM_SCOPE)?;
            }
            ELEM_USEROP_HEAD
            | ELEM_VARNODE_SYM_HEAD
            | ELEM_CONTEXT_SYM_HEAD
            | ELEM_VALUE_SYM_HEAD
            | ELEM_NAME_SYM_HEAD
            | ELEM_VALUEMAP_SYM_HEAD
            | ELEM_VARLIST_SYM_HEAD
            | ELEM_OPERAND_SYM_HEAD
            | ELEM_SUBTABLE_SYM_HEAD
            | ELEM_START_SYM_HEAD
            | ELEM_END_SYM_HEAD
            | ELEM_NEXT2_SYM_HEAD
            | ELEM_EPSILON_SYM_HEAD => {
                r.expect_element(child)?;
                let mut id = 0u32;
                let mut name: Option<&str> = None;
                let mut scope = 0u32;
                let keep_name_always =
                    !exec_only || matches!(child, ELEM_USEROP_HEAD | ELEM_CONTEXT_SYM_HEAD);
                while let Some((aid, val)) = r.next_attr()? {
                    match aid {
                        ATTR_ID => id = val.as_u32()?,
                        ATTR_NAME => {
                            let s = val.as_str()?;
                            let keep = keep_name_always
                                || (child == ELEM_VARNODE_SYM_HEAD)
                                || (child == ELEM_SUBTABLE_SYM_HEAD && s == "instruction");
                            if keep {
                                name = Some(s);
                            }
                        }
                        ATTR_SCOPE => scope = val.as_u32()?,
                        _ => {}
                    }
                }
                r.close_element(child)?;
                let slot = ensure_symbol(symbols, id, stream_limit)?;
                if exec_only && scope != 0 && !keep_name_always {
                    slot.name = StrSpan::EMPTY;
                } else {
                    slot.name = match name {
                        Some(s) => arena.push_str(s)?,
                        None => StrSpan::EMPTY,
                    };
                }
                slot.scope = scope;
            }
            ELEM_USEROP => {
                r.expect_element(ELEM_USEROP)?;
                let mut id = 0u32;
                let mut index = 0u32;
                while let Some((aid, val)) = r.next_attr()? {
                    match aid {
                        ATTR_ID => id = val.as_u32()?,
                        ATTR_INDEX => index = val.as_u32()?,
                        _ => {}
                    }
                }
                r.close_element(ELEM_USEROP)?;
                if index >= MAX_USER_OPS {
                    return Err(SleighError::SlaFormat(format!(
                        "userop index {index} exceeds limit {MAX_USER_OPS}"
                    )));
                }
                let slot = ensure_symbol(symbols, id, stream_limit)?;
                slot.kind = SymbolKind::UserOp;
                user_ops.push((index, arena.str(slot.name).to_string()));
            }
            ELEM_VARNODE_SYM => {
                r.expect_element(ELEM_VARNODE_SYM)?;
                let mut id = 0u32;
                let mut raw_space = 0u32;
                let mut offset = 0u64;
                let mut size = 0u32;
                while let Some((aid, val)) = r.next_attr()? {
                    match aid {
                        ATTR_ID => id = val.as_u32()?,
                        ATTR_SPACE => raw_space = val.as_space()?,
                        ATTR_OFF => offset = val.as_u64()?,
                        ATTR_SIZE => size = val.as_u32()?,
                        _ => {}
                    }
                }
                r.close_element(ELEM_VARNODE_SYM)?;
                ensure_symbol(symbols, id, stream_limit)?.kind = SymbolKind::Varnode {
                    raw_space,
                    offset,
                    size,
                };
            }
            ELEM_CONTEXT_SYM => {
                r.expect_element(ELEM_CONTEXT_SYM)?;
                let mut id = 0u32;
                let mut varnode_id = 0u32;
                let mut low = 0u8;
                let mut high = 0u8;
                let mut flow = true;
                while let Some((aid, val)) = r.next_attr()? {
                    match aid {
                        ATTR_ID => id = val.as_u32()?,
                        ATTR_VARNODE => varnode_id = val.as_u32()?,
                        ATTR_LOW => low = u8::try_from(val.as_u32()?).unwrap_or(u8::MAX),
                        ATTR_HIGH => high = u8::try_from(val.as_u32()?).unwrap_or(u8::MAX),
                        ATTR_FLOW => flow = val.as_bool()?,
                        _ => {}
                    }
                }
                let field = parse_field_spec(r, ELEM_CONTEXTFIELD, true)?;
                r.close_element(ELEM_CONTEXT_SYM)?;
                let field_idx = push_bounded(&mut arena.fields, field, "fields")?;
                ensure_symbol(symbols, id, stream_limit)?.kind = SymbolKind::Context {
                    varnode_id,
                    low,
                    high,
                    flow,
                    field_idx,
                };
            }
            ELEM_VALUE_SYM => {
                r.expect_element(ELEM_VALUE_SYM)?;
                let id = read_id_attr(r)?;
                let expr = parse_pat_expr(r, arena)?;
                r.close_element(ELEM_VALUE_SYM)?;
                ensure_symbol(symbols, id, stream_limit)?.kind = SymbolKind::Value { expr };
            }
            ELEM_NAME_SYM => {
                r.expect_element(ELEM_NAME_SYM)?;
                let id = read_id_attr(r)?;
                let expr = parse_pat_expr(r, arena)?;
                let names_start = arena.name_spans.len() as u32;
                while let Some(c) = r.peek_element()? {
                    if c == ELEM_NAMETAB && !exec_only {
                        r.expect_element(ELEM_NAMETAB)?;
                        let mut nm = "";
                        while let Some((aid, val)) = r.next_attr()? {
                            if aid == ATTR_NAME {
                                nm = val.as_str()?;
                            }
                        }
                        r.close_element(ELEM_NAMETAB)?;
                        let sp = arena.push_str(nm)?;
                        let _idx = push_bounded(&mut arena.name_spans, sp, "name_spans")?;
                    } else {
                        let _o = r.open_element()?;
                        r.skip_element_body(c)?;
                    }
                }
                r.close_element(ELEM_NAME_SYM)?;
                let names = span_since(names_start, arena.name_spans.len());
                ensure_symbol(symbols, id, stream_limit)?.kind = SymbolKind::Name { expr, names };
            }
            ELEM_VALUEMAP_SYM => {
                r.expect_element(ELEM_VALUEMAP_SYM)?;
                let id = read_id_attr(r)?;
                let expr = parse_pat_expr(r, arena)?;
                let vals_start = arena.value_maps.len() as u32;
                while let Some(c) = r.peek_element()? {
                    if c == ELEM_VALUETAB {
                        r.expect_element(ELEM_VALUETAB)?;
                        let mut v = 0i64;
                        while let Some((aid, val)) = r.next_attr()? {
                            if aid == ATTR_VAL {
                                v = val.as_i64()?;
                            }
                        }
                        r.close_element(ELEM_VALUETAB)?;
                        let _idx = push_bounded(&mut arena.value_maps, v, "value_maps")?;
                    } else {
                        let _o = r.open_element()?;
                        r.skip_element_body(c)?;
                    }
                }
                r.close_element(ELEM_VALUEMAP_SYM)?;
                let values = span_since(vals_start, arena.value_maps.len());
                ensure_symbol(symbols, id, stream_limit)?.kind =
                    SymbolKind::ValueMap { expr, values };
            }
            ELEM_VARLIST_SYM => {
                r.expect_element(ELEM_VARLIST_SYM)?;
                let id = read_id_attr(r)?;
                let expr = parse_pat_expr(r, arena)?;
                let vars_start = arena.var_lists.len() as u32;
                while let Some(c) = r.peek_element()? {
                    match c {
                        ELEM_VAR => {
                            r.expect_element(ELEM_VAR)?;
                            let vid = read_id_attr(r)?;
                            r.close_element(ELEM_VAR)?;
                            if vid == NONE_U32 {
                                return Err(SleighError::SlaFormat(
                                    "varlist symbol id collides with sentinel".to_string(),
                                ));
                            }
                            let _idx = push_bounded(&mut arena.var_lists, vid, "var_lists")?;
                        }
                        ELEM_NULL => {
                            r.expect_element(ELEM_NULL)?;
                            r.close_element(ELEM_NULL)?;
                            let _idx = push_bounded(&mut arena.var_lists, NONE_U32, "var_lists")?;
                        }
                        other => {
                            let _o = r.open_element()?;
                            r.skip_element_body(other)?;
                        }
                    }
                }
                r.close_element(ELEM_VARLIST_SYM)?;
                let varnode_ids = span_since(vars_start, arena.var_lists.len());
                ensure_symbol(symbols, id, stream_limit)?.kind =
                    SymbolKind::VarList { expr, varnode_ids };
            }
            ELEM_OPERAND_SYM => {
                r.expect_element(ELEM_OPERAND_SYM)?;
                let mut id = 0u32;
                let mut subsym_id = NONE_U32;
                let mut rel_offset = 0i32;
                let mut offset_base = -1i32;
                let mut min_len = 0u32;
                while let Some((aid, val)) = r.next_attr()? {
                    match aid {
                        ATTR_ID => id = val.as_u32()?,
                        ATTR_SUBSYM => {
                            let sid = val.as_u32()?;
                            if sid == NONE_U32 {
                                return Err(SleighError::SlaFormat(
                                    "operand subsym id collides with sentinel".to_string(),
                                ));
                            }
                            subsym_id = sid;
                        }
                        ATTR_OFF => rel_offset = val.as_i32()?,
                        ATTR_BASE => offset_base = val.as_i32()?,
                        ATTR_MINLEN => min_len = val.as_u32()?,
                        _ => {}
                    }
                }
                // First child is always `localexp` (self `operand_exp`); optional second child is
                // the operand's defining expression (`defexp`). Validate unused children and roll
                // back the arena so dead `localexp` nodes are never retained.
                let mut child_idx = 0usize;
                let mut def_expr = NONE_U32;
                while r.peek_element()?.is_some() {
                    let saved_exprs = arena.pat_exprs.len();
                    let saved_fields = arena.fields.len();
                    let expr = parse_pat_expr(r, arena)?;
                    if child_idx == 1 {
                        def_expr = expr;
                    } else {
                        arena.pat_exprs.truncate(saved_exprs);
                        arena.fields.truncate(saved_fields);
                    }
                    child_idx += 1;
                }
                r.close_element(ELEM_OPERAND_SYM)?;
                ensure_symbol(symbols, id, stream_limit)?.kind = SymbolKind::Operand(OperandSym {
                    rel_offset,
                    offset_base,
                    min_len,
                    subsym_id,
                    def_expr,
                });
            }
            ELEM_SUBTABLE_SYM => {
                r.expect_element(ELEM_SUBTABLE_SYM)?;
                let mut id = 0u32;
                let mut numct = 0u32;
                while let Some((aid, val)) = r.next_attr()? {
                    match aid {
                        ATTR_ID => id = val.as_u32()?,
                        ATTR_NUMCT => numct = val.as_u32()?,
                        _ => {}
                    }
                }
                if numct > MAX_SUBTABLE_CTORS {
                    return Err(SleighError::SlaFormat(format!(
                        "subtable constructor count {numct} exceeds limit {MAX_SUBTABLE_CTORS}"
                    )));
                }
                let ctors_start = arena.constructors.len() as u32;
                let mut ctor_count = 0u32;
                let mut decision = NONE_U32;
                while let Some(c) = r.peek_element()? {
                    match c {
                        ELEM_CONSTRUCTOR => {
                            if ctor_count >= MAX_SUBTABLE_CTORS {
                                return Err(SleighError::SlaFormat(format!(
                                    "subtable constructor count exceeds limit {MAX_SUBTABLE_CTORS}"
                                )));
                            }
                            let ctor = parse_constructor(r, arena, exec_only)?;
                            let _idx = push_bounded(&mut arena.constructors, ctor, "constructors")?;
                            ctor_count += 1;
                        }
                        ELEM_DECISION => decision = parse_decision(r, arena, &mut dec_scratch)?,
                        other => {
                            let _o = r.open_element()?;
                            r.skip_element_body(other)?;
                        }
                    }
                }
                r.close_element(ELEM_SUBTABLE_SYM)?;
                let constructors = span_since(ctors_start, arena.constructors.len());
                ensure_symbol(symbols, id, stream_limit)?.kind = SymbolKind::Subtable {
                    constructors,
                    decision,
                };
            }
            ELEM_START_SYM | ELEM_END_SYM | ELEM_NEXT2_SYM | ELEM_EPSILON_SYM => {
                r.expect_element(child)?;
                let id = read_id_attr(r)?;
                r.close_element(child)?;
                let kind = match child {
                    ELEM_START_SYM => SymbolKind::Start,
                    ELEM_END_SYM => SymbolKind::End,
                    ELEM_NEXT2_SYM => SymbolKind::Next2,
                    _ => SymbolKind::Epsilon,
                };
                ensure_symbol(symbols, id, stream_limit)?.kind = kind;
            }
            other => {
                let _o = r.open_element()?;
                r.skip_element_body(other)?;
            }
        }
    }
    r.close_element(ELEM_SYMBOL_TABLE)?;
    Ok(())
}

fn read_id_attr(r: &mut PackedReader<'_>) -> Result<u32, SleighError> {
    let mut id = 0u32;
    while let Some((aid, val)) = r.next_attr()? {
        if aid == ATTR_ID {
            id = val.as_u32()?;
        }
    }
    Ok(id)
}

fn parse_field_spec(
    r: &mut PackedReader<'_>,
    elem_id: u16,
    default_be: bool,
) -> Result<FieldSpec, SleighError> {
    r.expect_element(elem_id)?;
    let mut spec = FieldSpec {
        start_bit: 0,
        end_bit: 0,
        start_byte: 0,
        end_byte: 0,
        shift: 0,
        sign_bit: false,
        big_endian: default_be,
    };
    while let Some((aid, val)) = r.next_attr()? {
        match aid {
            ATTR_BIGENDIAN => spec.big_endian = val.as_bool()?,
            ATTR_SIGNBIT => spec.sign_bit = val.as_bool()?,
            ATTR_STARTBIT => spec.start_bit = val.as_u32()?,
            ATTR_ENDBIT => spec.end_bit = val.as_u32()?,
            ATTR_STARTBYTE => spec.start_byte = val.as_u32()?,
            ATTR_ENDBYTE => spec.end_byte = val.as_u32()?,
            ATTR_SHIFT => spec.shift = val.as_u32()?,
            _ => {}
        }
    }
    r.close_element(elem_id)?;
    Ok(spec)
}

fn parse_pat_expr(r: &mut PackedReader<'_>, arena: &mut SlaArena) -> Result<u32, SleighError> {
    let eid = r
        .peek_element()?
        .ok_or_else(|| SleighError::SlaFormat("expected pattern expression element".to_string()))?;
    let node = match eid {
        ELEM_TOKENFIELD => {
            let fs = parse_field_spec(r, ELEM_TOKENFIELD, false)?;
            PatExpr::TokenField(push_bounded(&mut arena.fields, fs, "fields")?)
        }
        ELEM_CONTEXTFIELD => {
            let fs = parse_field_spec(r, ELEM_CONTEXTFIELD, true)?;
            PatExpr::ContextField(push_bounded(&mut arena.fields, fs, "fields")?)
        }
        ELEM_INTB => {
            r.expect_element(ELEM_INTB)?;
            let mut v = 0i64;
            while let Some((aid, val)) = r.next_attr()? {
                if aid == ATTR_VAL {
                    v = val.as_i64()?;
                }
            }
            r.close_element(ELEM_INTB)?;
            PatExpr::Const(v)
        }
        ELEM_START_EXP => {
            r.expect_element(ELEM_START_EXP)?;
            r.close_element(ELEM_START_EXP)?;
            PatExpr::Start
        }
        ELEM_END_EXP => {
            r.expect_element(ELEM_END_EXP)?;
            r.close_element(ELEM_END_EXP)?;
            PatExpr::End
        }
        ELEM_NEXT2_EXP => {
            r.expect_element(ELEM_NEXT2_EXP)?;
            r.close_element(ELEM_NEXT2_EXP)?;
            PatExpr::Next2
        }
        ELEM_OPERAND_EXP => {
            r.expect_element(ELEM_OPERAND_EXP)?;
            let mut index = 0u32;
            let mut table_id = 0u32;
            let mut ctor_idx = 0u32;
            while let Some((aid, val)) = r.next_attr()? {
                match aid {
                    ATTR_INDEX => index = val.as_u32()?,
                    ATTR_TABLE => table_id = val.as_u32()?,
                    ATTR_CT => ctor_idx = val.as_u32()?,
                    _ => {}
                }
            }
            r.close_element(ELEM_OPERAND_EXP)?;
            PatExpr::Operand {
                index,
                table_id,
                ctor_idx,
            }
        }
        ELEM_MINUS_EXP | ELEM_NOT_EXP => {
            r.expect_element(eid)?;
            while r.next_attr()?.is_some() {}
            let inner = parse_pat_expr(r, arena)?;
            r.close_element(eid)?;
            if eid == ELEM_MINUS_EXP {
                PatExpr::Minus(inner)
            } else {
                PatExpr::Not(inner)
            }
        }
        ELEM_PLUS_EXP | ELEM_SUB_EXP | ELEM_MULT_EXP | ELEM_DIV_EXP | ELEM_LSHIFT_EXP
        | ELEM_RSHIFT_EXP | ELEM_AND_EXP | ELEM_OR_EXP | ELEM_XOR_EXP => {
            r.expect_element(eid)?;
            while r.next_attr()?.is_some() {}
            let lhs = parse_pat_expr(r, arena)?;
            let rhs = parse_pat_expr(r, arena)?;
            r.close_element(eid)?;
            match eid {
                ELEM_PLUS_EXP => PatExpr::Plus(lhs, rhs),
                ELEM_SUB_EXP => PatExpr::Sub(lhs, rhs),
                ELEM_MULT_EXP => PatExpr::Mult(lhs, rhs),
                ELEM_DIV_EXP => PatExpr::Div(lhs, rhs),
                ELEM_LSHIFT_EXP => PatExpr::LeftShift(lhs, rhs),
                ELEM_RSHIFT_EXP => PatExpr::RightShift(lhs, rhs),
                ELEM_AND_EXP => PatExpr::And(lhs, rhs),
                ELEM_OR_EXP => PatExpr::Or(lhs, rhs),
                _ => PatExpr::Xor(lhs, rhs),
            }
        }
        other => {
            return Err(SleighError::SlaFormat(format!(
                "unexpected pattern expression element id {other}"
            )));
        }
    };
    push_bounded(&mut arena.pat_exprs, node, "pat_exprs")
}

fn parse_pat_block(r: &mut PackedReader<'_>, arena: &mut SlaArena) -> Result<u32, SleighError> {
    r.expect_element(ELEM_PAT_BLOCK)?;
    let mut offset = 0u32;
    let mut nonzero = 0u32;
    while let Some((aid, val)) = r.next_attr()? {
        match aid {
            ATTR_OFF => offset = val.as_u32()?,
            ATTR_NONZERO => nonzero = val.as_u32()?,
            _ => {}
        }
    }
    let masks_start = arena.mask_words.len() as u32;
    while let Some(c) = r.peek_element()? {
        if c == ELEM_MASK_WORD {
            r.expect_element(ELEM_MASK_WORD)?;
            let mut mask = 0u32;
            let mut mval = 0u32;
            while let Some((aid, val)) = r.next_attr()? {
                match aid {
                    ATTR_MASK => mask = val.as_u32()?,
                    ATTR_VAL => mval = val.as_u32()?,
                    _ => {}
                }
            }
            r.close_element(ELEM_MASK_WORD)?;
            let _idx = push_bounded(
                &mut arena.mask_words,
                MaskWord { mask, val: mval },
                "mask_words",
            )?;
        } else {
            let _o = r.open_element()?;
            r.skip_element_body(c)?;
        }
    }
    r.close_element(ELEM_PAT_BLOCK)?;
    let pb = PatBlock {
        offset,
        nonzero,
        masks: span_since(masks_start, arena.mask_words.len()),
    };
    push_bounded(&mut arena.pat_blocks, pb, "pat_blocks")
}

fn parse_disjoint_pat(
    r: &mut PackedReader<'_>,
    arena: &mut SlaArena,
    ctor_idx: u32,
    out: &mut Vec<PatPair>,
) -> Result<(), SleighError> {
    let eid = r.open_element()?;
    match eid {
        ELEM_INSTRUCT_PAT => {
            let inst = parse_pat_block(r, arena)?;
            r.close_element(ELEM_INSTRUCT_PAT)?;
            out.push(PatPair {
                ctx: NONE_U32,
                inst,
                ctor_idx,
            });
        }
        ELEM_CONTEXT_PAT => {
            let ctx = parse_pat_block(r, arena)?;
            r.close_element(ELEM_CONTEXT_PAT)?;
            out.push(PatPair {
                ctx,
                inst: NONE_U32,
                ctor_idx,
            });
        }
        ELEM_COMBINE_PAT => {
            r.expect_element(ELEM_CONTEXT_PAT)?;
            let ctx = parse_pat_block(r, arena)?;
            r.close_element(ELEM_CONTEXT_PAT)?;
            r.expect_element(ELEM_INSTRUCT_PAT)?;
            let inst = parse_pat_block(r, arena)?;
            r.close_element(ELEM_INSTRUCT_PAT)?;
            r.close_element(ELEM_COMBINE_PAT)?;
            out.push(PatPair {
                ctx,
                inst,
                ctor_idx,
            });
        }
        ELEM_OR_PAT => {
            while r.peek_element()?.is_some() {
                parse_disjoint_pat(r, arena, ctor_idx, out)?;
            }
            r.close_element(ELEM_OR_PAT)?;
        }
        other => {
            return Err(SleighError::SlaFormat(format!(
                "unexpected pattern element id {other}"
            )));
        }
    }
    Ok(())
}

fn parse_decision(
    r: &mut PackedReader<'_>,
    arena: &mut SlaArena,
    scratch: &mut DecisionScratch,
) -> Result<u32, SleighError> {
    r.expect_element(ELEM_DECISION)?;
    let mut start_bit = 0u32;
    let mut size = 0u32;
    let mut context_decision = false;
    while let Some((aid, val)) = r.next_attr()? {
        match aid {
            ATTR_STARTBIT => start_bit = val.as_u32()?,
            ATTR_SIZE => size = val.as_u32()?,
            ATTR_CONTEXT => context_decision = val.as_bool()?,
            _ => {}
        }
    }
    // Reserve parent slot before descending so every child index is strictly `> slot`.
    let slot = push_bounded(&mut arena.decisions, DecisionNode::default(), "decisions")?;
    let pair_base = scratch.pairs.len();
    let child_base = scratch.children.len();
    while let Some(c) = r.peek_element()? {
        match c {
            ELEM_PAIR => {
                r.expect_element(ELEM_PAIR)?;
                let mut ctor_idx = 0u32;
                while let Some((aid, val)) = r.next_attr()? {
                    if aid == ATTR_ID {
                        ctor_idx = val.as_u32()?;
                    }
                }
                parse_disjoint_pat(r, arena, ctor_idx, &mut scratch.pairs)?;
                r.close_element(ELEM_PAIR)?;
            }
            ELEM_DECISION => {
                let cid = parse_decision(r, arena, scratch)?;
                scratch.children.push(cid);
            }
            other => {
                let _o = r.open_element()?;
                r.skip_element_body(other)?;
            }
        }
    }
    r.close_element(ELEM_DECISION)?;
    let pairs = extend_bounded(
        &mut arena.pat_pairs,
        &scratch.pairs[pair_base..],
        "pat_pairs",
    )?;
    scratch.pairs.truncate(pair_base);
    let children = extend_bounded(
        &mut arena.decision_children,
        &scratch.children[child_base..],
        "decision_children",
    )?;
    scratch.children.truncate(child_base);
    arena.decisions[slot as usize] = DecisionNode {
        start_bit,
        size,
        pairs,
        children,
        context_decision,
    };
    Ok(slot)
}

fn parse_constructor(
    r: &mut PackedReader<'_>,
    arena: &mut SlaArena,
    exec_only: bool,
) -> Result<Constructor, SleighError> {
    r.expect_element(ELEM_CONSTRUCTOR)?;
    let mut first_whitespace = -1i32;
    let mut min_len = 0u32;
    while let Some((aid, val)) = r.next_attr()? {
        match aid {
            ATTR_FIRST => first_whitespace = val.as_i32()?,
            ATTR_LENGTH => min_len = val.as_u32()?,
            ATTR_PARENT => {
                let _parent = val.as_u32()?;
            }
            _ => {}
        }
    }
    let ops_start = arena.operands.len() as u32;
    let pp_start = arena.print_pieces.len() as u32;
    let cc_start = arena.context_changes.len() as u32;
    let nt_start = arena.named_tpls.len() as u32;
    let mut main_tpl = NONE_U32;
    while let Some(c) = r.peek_element()? {
        match c {
            ELEM_OPER => {
                r.expect_element(ELEM_OPER)?;
                let oid = read_id_attr(r)?;
                r.close_element(ELEM_OPER)?;
                let _idx = push_bounded(&mut arena.operands, oid, "operands")?;
            }
            ELEM_PRINT => {
                r.expect_element(ELEM_PRINT)?;
                if exec_only {
                    r.skip_element_body(ELEM_PRINT)?;
                } else {
                    let mut piece = "";
                    while let Some((aid, val)) = r.next_attr()? {
                        if aid == ATTR_PIECE {
                            piece = val.as_str()?;
                        }
                    }
                    r.close_element(ELEM_PRINT)?;
                    let sp = arena.push_str(piece)?;
                    let _idx = push_bounded(
                        &mut arena.print_pieces,
                        PrintPiece::literal(sp),
                        "print_pieces",
                    )?;
                }
            }
            ELEM_OPPRINT => {
                r.expect_element(ELEM_OPPRINT)?;
                if exec_only {
                    r.skip_element_body(ELEM_OPPRINT)?;
                } else {
                    let oid = read_id_attr(r)?;
                    r.close_element(ELEM_OPPRINT)?;
                    let _idx = push_bounded(
                        &mut arena.print_pieces,
                        PrintPiece::operand(oid),
                        "print_pieces",
                    )?;
                }
            }
            ELEM_CONTEXT_OP => {
                r.expect_element(ELEM_CONTEXT_OP)?;
                let mut word_idx = 0u32;
                let mut shift = 0u32;
                let mut mask = 0u32;
                while let Some((aid, val)) = r.next_attr()? {
                    match aid {
                        ATTR_I => word_idx = val.as_u32()?,
                        ATTR_SHIFT => shift = val.as_u32()?,
                        ATTR_MASK => mask = val.as_u32()?,
                        _ => {}
                    }
                }
                let expr = parse_pat_expr(r, arena)?;
                r.close_element(ELEM_CONTEXT_OP)?;
                let _idx = push_bounded(
                    &mut arena.context_changes,
                    ContextChange::Op {
                        word_idx,
                        shift,
                        mask,
                        expr,
                    },
                    "context_changes",
                )?;
            }
            ELEM_COMMIT => {
                r.expect_element(ELEM_COMMIT)?;
                let mut sym_id = 0u32;
                let mut word_idx = 0u32;
                let mut mask = 0u32;
                while let Some((aid, val)) = r.next_attr()? {
                    match aid {
                        ATTR_ID => sym_id = val.as_u32()?,
                        ATTR_NUMBER => word_idx = val.as_u32()?,
                        ATTR_MASK => mask = val.as_u32()?,
                        _ => {}
                    }
                }
                r.close_element(ELEM_COMMIT)?;
                let _idx = push_bounded(
                    &mut arena.context_changes,
                    ContextChange::Commit {
                        sym_id,
                        word_idx,
                        mask,
                    },
                    "context_changes",
                )?;
            }
            ELEM_CONSTRUCT_TPL => {
                let tpl = parse_construct_tpl(r, arena)?;
                let sec = tpl.section_id;
                let tpl_idx = push_bounded(&mut arena.construct_tpls, tpl, "construct_tpls")?;
                if sec < 0 {
                    main_tpl = tpl_idx;
                } else {
                    let _idx = push_bounded(
                        &mut arena.named_tpls,
                        NamedTpl {
                            section_id: sec as u32,
                            tpl_idx,
                        },
                        "named_tpls",
                    )?;
                }
            }
            other => {
                let _o = r.open_element()?;
                r.skip_element_body(other)?;
            }
        }
    }
    r.close_element(ELEM_CONSTRUCTOR)?;
    Ok(Constructor {
        operands: span_since(ops_start, arena.operands.len()),
        print_pieces: span_since(pp_start, arena.print_pieces.len()),
        context_changes: span_since(cc_start, arena.context_changes.len()),
        named_tpls: span_since(nt_start, arena.named_tpls.len()),
        first_whitespace,
        min_len,
        main_tpl,
    })
}

fn parse_construct_tpl(
    r: &mut PackedReader<'_>,
    arena: &mut SlaArena,
) -> Result<ConstructTpl, SleighError> {
    r.expect_element(ELEM_CONSTRUCT_TPL)?;
    let mut section_id = -1i32;
    let mut delay_slot = 0u32;
    let mut num_labels = 0u32;
    while let Some((aid, val)) = r.next_attr()? {
        match aid {
            ATTR_SECTION => section_id = val.as_i32()?,
            ATTR_DELAY => delay_slot = val.as_u32()?,
            ATTR_LABELS => {
                let labels = val.as_u32()?;
                if labels > MAX_TPL_LABELS {
                    return Err(SleighError::SlaFormat(format!(
                        "template label count {labels} exceeds limit {MAX_TPL_LABELS}"
                    )));
                }
                num_labels = labels;
            }
            _ => {}
        }
    }
    let mut result = NONE_U32;
    if let Some(first) = r.peek_element()? {
        if first == ELEM_NULL {
            r.expect_element(ELEM_NULL)?;
            r.close_element(ELEM_NULL)?;
        } else if first == ELEM_HANDLE_TPL {
            let h = parse_handle_tpl(r, arena)?;
            result = push_bounded(&mut arena.handle_tpls, h, "handle_tpls")?;
        }
    }
    let ops_start = arena.op_tpls.len() as u32;
    while let Some(c) = r.peek_element()? {
        if c == ELEM_OP_TPL {
            let op = parse_op_tpl(r, arena)?;
            let _idx = push_bounded(&mut arena.op_tpls, op, "op_tpls")?;
        } else {
            let _o = r.open_element()?;
            r.skip_element_body(c)?;
        }
    }
    r.close_element(ELEM_CONSTRUCT_TPL)?;
    Ok(ConstructTpl {
        delay_slot,
        num_labels,
        section_id,
        result,
        ops: span_since(ops_start, arena.op_tpls.len()),
    })
}

#[inline]
fn parse_const_tpl(
    r: &mut PackedReader<'_>,
    arena: &mut SlaArena,
) -> Result<PackedConstTpl, SleighError> {
    let eid = r.open_element()?;
    let res = match eid {
        ELEM_CONST_REAL => {
            let mut v = 0u64;
            while let Some((aid, val)) = r.next_attr()? {
                if aid == ATTR_VAL {
                    v = val.as_u64()?;
                }
            }
            ConstTpl::Real(v)
        }
        ELEM_CONST_HANDLE => {
            let mut index = 0u32;
            let mut select = 0u8;
            let mut plus = 0u64;
            while let Some((aid, val)) = r.next_attr()? {
                match aid {
                    ATTR_VAL => index = val.as_u32()?,
                    ATTR_S => select = u8::try_from(val.as_u32()?).unwrap_or(0),
                    ATTR_PLUS => plus = val.as_u64()?,
                    _ => {}
                }
            }
            ConstTpl::Handle {
                index,
                select,
                plus,
            }
        }
        ELEM_CONST_SPACEID => {
            let mut sp = 0u32;
            while let Some((aid, val)) = r.next_attr()? {
                if aid == ATTR_SPACE {
                    sp = val.as_space()?;
                }
            }
            ConstTpl::SpaceId(sp)
        }
        ELEM_CONST_RELATIVE => {
            let mut v = 0u64;
            while let Some((aid, val)) = r.next_attr()? {
                if aid == ATTR_VAL {
                    v = val.as_u64()?;
                }
            }
            ConstTpl::Relative(v)
        }
        other => {
            let ct = match other {
                ELEM_CONST_START => ConstTpl::Start,
                ELEM_CONST_NEXT => ConstTpl::Next,
                ELEM_CONST_NEXT2 => ConstTpl::Next2,
                ELEM_CONST_CURSPACE => ConstTpl::CurSpace,
                ELEM_CONST_CURSPACE_SIZE => ConstTpl::CurSpaceSize,
                ELEM_CONST_FLOWREF => ConstTpl::FlowRef,
                ELEM_CONST_FLOWREF_SIZE => ConstTpl::FlowRefSize,
                ELEM_CONST_FLOWDEST => ConstTpl::FlowDest,
                ELEM_CONST_FLOWDEST_SIZE => ConstTpl::FlowDestSize,
                bad => {
                    return Err(SleighError::SlaFormat(format!(
                        "unexpected const_tpl element id {bad}"
                    )));
                }
            };
            while r.next_attr()?.is_some() {}
            ct
        }
    };
    r.close_element(eid)?;
    arena.pack_const(res)
}

#[inline]
fn parse_varnode_tpl(
    r: &mut PackedReader<'_>,
    arena: &mut SlaArena,
) -> Result<PackedVarnodeTpl, SleighError> {
    r.expect_element(ELEM_VARNODE_TPL)?;
    let space = parse_const_tpl(r, arena)?;
    let offset = parse_const_tpl(r, arena)?;
    let size = parse_const_tpl(r, arena)?;
    r.close_element(ELEM_VARNODE_TPL)?;
    Ok(PackedVarnodeTpl {
        space,
        offset,
        size,
    })
}

fn parse_handle_tpl(
    r: &mut PackedReader<'_>,
    arena: &mut SlaArena,
) -> Result<PackedHandleTpl, SleighError> {
    r.expect_element(ELEM_HANDLE_TPL)?;
    let space = parse_const_tpl(r, arena)?;
    let size = parse_const_tpl(r, arena)?;
    let ptr_space = parse_const_tpl(r, arena)?;
    let ptr_offset = parse_const_tpl(r, arena)?;
    let ptr_size = parse_const_tpl(r, arena)?;
    let temp_space = parse_const_tpl(r, arena)?;
    let temp_offset = parse_const_tpl(r, arena)?;
    r.close_element(ELEM_HANDLE_TPL)?;
    Ok(PackedHandleTpl {
        space,
        size,
        ptr_space,
        ptr_offset,
        ptr_size,
        temp_space,
        temp_offset,
    })
}

fn parse_op_tpl(r: &mut PackedReader<'_>, arena: &mut SlaArena) -> Result<OpTpl, SleighError> {
    r.expect_element(ELEM_OP_TPL)?;
    let mut code = 0u32;
    while let Some((aid, val)) = r.next_attr()? {
        if aid == ATTR_CODE {
            code = val.as_u32()?;
        }
    }
    let output = match r.peek_element()? {
        Some(ELEM_NULL) => {
            r.expect_element(ELEM_NULL)?;
            r.close_element(ELEM_NULL)?;
            NONE_U32
        }
        Some(ELEM_VARNODE_TPL) => {
            let vn = parse_varnode_tpl(r, arena)?;
            push_bounded(&mut arena.varnode_tpls, vn, "varnode_tpls")?
        }
        other => {
            return Err(SleighError::SlaFormat(format!(
                "expected op_tpl output, got {other:?}"
            )));
        }
    };
    let inp_start = arena.varnode_tpls.len() as u32;
    while let Some(c) = r.peek_element()? {
        if c == ELEM_VARNODE_TPL {
            let vn = parse_varnode_tpl(r, arena)?;
            let _idx = push_bounded(&mut arena.varnode_tpls, vn, "varnode_tpls")?;
        } else {
            let _o = r.open_element()?;
            r.skip_element_body(c)?;
        }
    }
    r.close_element(ELEM_OP_TPL)?;
    Ok(OpTpl {
        code,
        output,
        inputs: span_since(inp_start, arena.varnode_tpls.len()),
    })
}

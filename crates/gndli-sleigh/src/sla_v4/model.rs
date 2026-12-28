//! In-memory `.sla` v4 specification model.

use gndli_core::{AddressSpaceId, AddressSpaceKind, DEFAULT_RAM_SPACE};
use serde::{Deserialize, Serialize};

use crate::context::{ContextFieldDef, MAX_CONTEXT_BYTES};
use crate::error::SleighError;
use crate::model::{RegisterDef, SpaceDef};
use crate::sla_v4::arena::{
    SlaArena, Span, StrSpan, add_span_len, claim_opt_unique, claim_unique, valid_opt_idx,
};
use crate::sla_v4::decode::{
    ATTR_ALIGN, ATTR_BIGENDIAN, ATTR_DEFAULTSPACE, ATTR_MAXDELAY, ATTR_NUMSECTIONS, ATTR_UNIQBASE,
    ATTR_UNIQMASK, ATTR_VERSION, ELEM_SLEIGH, ELEM_SOURCEFILES, ELEM_SPACE, ELEM_SPACE_OTHER,
    ELEM_SPACE_UNIQUE, ELEM_SPACES, ELEM_SYMBOL_TABLE, PackedReader,
};
use crate::sla_v4::parse::{RawSpaceDraft, parse_space, parse_symbol_table};

/// Maximum allowed raw address-space index / table length in a `.sla` v4 stream.
pub(crate) const MAX_RAW_SPACES: u32 = 4_096;

/// Maximum allowed `define pcodeop` userop index / table length in a `.sla` v4 stream.
pub(crate) const MAX_USER_OPS: u32 = 16_384;

/// Maximum allowed symbol-table size in a `.sla` v4 stream.
pub(crate) const MAX_SYMBOLS: u32 = 1_000_000;

/// Maximum allowed constructors inside a single subtable in a `.sla` v4 stream.
pub(crate) const MAX_SUBTABLE_CTORS: u32 = 131_072;

/// Maximum allowed relative-branch labels inside a single constructor template.
pub(crate) const MAX_TPL_LABELS: u32 = 4_096;

/// Raw address space entry indexed by Ghidra's wire space index (`0` = implicit `const`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct RawSpace {
    pub mapped_id: AddressSpaceId,
    pub addr_bytes: u8,
    pub wordsize: u32,
}

impl RawSpace {
    pub(crate) fn wrap_offset(&self, offset: u64) -> u64 {
        let bits = u32::from(self.addr_bytes).saturating_mul(8);
        if bits == 0 || bits >= 64 {
            offset
        } else {
            offset & ((1u64 << bits) - 1)
        }
    }
}

/// Token or context bitfield descriptor.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(crate) struct FieldSpec {
    pub start_bit: u32,
    pub end_bit: u32,
    pub start_byte: u32,
    pub end_byte: u32,
    pub shift: u32,
    pub sign_bit: bool,
    pub big_endian: bool,
}

/// Flat, post-order pattern expression AST node (child indices reference `SlaArena::pat_exprs`
/// strictly before this node; field indices reference `SlaArena::fields`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PatExpr {
    TokenField(u32),
    ContextField(u32),
    Const(i64),
    Start,
    End,
    Next2,
    Operand {
        index: u32,
        table_id: u32,
        ctor_idx: u32,
    },
    Plus(u32, u32),
    Sub(u32, u32),
    Mult(u32, u32),
    Div(u32, u32),
    LeftShift(u32, u32),
    RightShift(u32, u32),
    And(u32, u32),
    Or(u32, u32),
    Xor(u32, u32),
    Minus(u32),
    Not(u32),
}

/// One big-endian 32-bit `(mask, val)` chunk inside a [`PatBlock`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MaskWord {
    pub mask: u32,
    pub val: u32,
}

/// Bitmask pattern block over instruction or context words (big-endian 32-bit chunks).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PatBlock {
    pub offset: u32,
    pub nonzero: u32,
    /// Span into `SlaArena::mask_words`.
    pub masks: Span,
}

/// Single disjoint `(ctx_block, inst_block) -> ctor_idx` leaf entry inside a [`DecisionNode`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PatPair {
    /// Index into `SlaArena::pat_blocks`, or [`NONE_U32`].
    pub ctx: u32,
    /// Index into `SlaArena::pat_blocks`, or [`NONE_U32`].
    pub inst: u32,
    pub ctor_idx: u32,
}

/// Flat decision-tree node used to select a matching constructor inside a subtable.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DecisionNode {
    pub start_bit: u32,
    pub size: u32,
    /// Span into `SlaArena::pat_pairs`.
    pub pairs: Span,
    /// Span into `SlaArena::decision_children` (each child index is strictly `> self_idx`).
    pub children: Span,
    pub context_decision: bool,
}

/// Context-register mutation or deferred `globalset` commit on a constructor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ContextChange {
    Op {
        word_idx: u32,
        shift: u32,
        mask: u32,
        /// Index into `SlaArena::pat_exprs`.
        expr: u32,
    },
    Commit {
        sym_id: u32,
        word_idx: u32,
        mask: u32,
    },
}

/// Constant template atom inside a `VarnodeTpl` or `HandleTpl`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(crate) enum ConstTpl {
    Real(u64),
    Handle { index: u32, select: u8, plus: u64 },
    Start,
    Next,
    Next2,
    CurSpace,
    CurSpaceSize,
    SpaceId(u32),
    Relative(u64),
    FlowRef,
    FlowRefSize,
    FlowDest,
    FlowDestSize,
}

/// Varnode template `(space, offset, size)`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(crate) struct VarnodeTpl {
    pub space: ConstTpl,
    pub offset: ConstTpl,
    pub size: ConstTpl,
}

/// Constructor export handle template (7 `ConstTpl` children).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(crate) struct HandleTpl {
    pub space: ConstTpl,
    pub size: ConstTpl,
    pub ptr_space: ConstTpl,
    pub ptr_offset: ConstTpl,
    pub ptr_size: ConstTpl,
    pub temp_space: ConstTpl,
    pub temp_offset: ConstTpl,
}

/// P-Code operation template (or pseudo-op `BUILD=60`, `DELAY_SLOT=61`, `LABELBUILD=65`, `CROSSBUILD=66`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OpTpl {
    pub code: u32,
    /// Index into `SlaArena::varnode_tpls`, or [`NONE_U32`].
    pub output: u32,
    /// Span into `SlaArena::varnode_tpls`.
    pub inputs: Span,
}

/// Constructor semantic template (main section or named section).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ConstructTpl {
    pub delay_slot: u32,
    pub num_labels: u32,
    pub section_id: i32,
    /// Index into `SlaArena::handle_tpls`, or [`NONE_U32`].
    pub result: u32,
    /// Span into `SlaArena::op_tpls`.
    pub ops: Span,
}

/// Named-section template entry attached to a [`Constructor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NamedTpl {
    pub section_id: u32,
    /// Index into `SlaArena::construct_tpls`.
    pub tpl_idx: u32,
}

/// Single SLEIGH constructor inside a subtable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Constructor {
    /// Span into `SlaArena::operands`.
    pub operands: Span,
    /// Span into `SlaArena::print_pieces`.
    pub print_pieces: Span,
    /// Span into `SlaArena::context_changes`.
    pub context_changes: Span,
    /// Span into `SlaArena::named_tpls`.
    pub named_tpls: Span,
    pub first_whitespace: i32,
    pub min_len: u32,
    /// Index into `SlaArena::construct_tpls`, or [`NONE_U32`].
    pub main_tpl: u32,
}

/// Operand symbol payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OperandSym {
    pub rel_offset: i32,
    pub offset_base: i32,
    pub min_len: u32,
    /// Symbol ID, or [`NONE_U32`].
    pub subsym_id: u32,
    /// Index into `SlaArena::pat_exprs`, or [`NONE_U32`].
    pub def_expr: u32,
}

/// Symbol body variants indexed by symbol ID (all `Copy`, referencing [`SlaArena`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum SymbolKind {
    #[default]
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
        /// Index into `SlaArena::fields`.
        field_idx: u32,
    },
    Value {
        expr: u32,
    },
    Name {
        expr: u32,
        /// Span into `SlaArena::name_spans`.
        names: Span,
    },
    ValueMap {
        expr: u32,
        /// Span into `SlaArena::value_maps`.
        values: Span,
    },
    VarList {
        expr: u32,
        /// Span into `SlaArena::var_lists` ([`NONE_U32`] represents `null`).
        varnode_ids: Span,
    },
    Operand(OperandSym),
    Subtable {
        /// Span into `SlaArena::constructors`.
        constructors: Span,
        /// Index into `SlaArena::decisions`, or [`NONE_U32`].
        decision: u32,
    },
    Start,
    End,
    Next2,
    Epsilon,
}

/// Entry in the flat `.sla` symbol table.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SlaSymbol {
    pub name: StrSpan,
    pub scope: u32,
    pub kind: SymbolKind,
}

/// Fully parsed `.sla` v4 specification backed by contiguous [`SlaArena`] pools.
#[derive(Clone, Debug)]
pub(crate) struct SlaSpec {
    pub big_endian: bool,
    pub alignment: u32,
    pub unique_base: u64,
    pub unique_mask: u32,
    pub max_delay: u32,
    pub num_sections: u32,
    pub raw_spaces: Vec<Option<RawSpace>>,
    pub spaces: Vec<SpaceDef>,
    pub default_space_raw: u32,
    pub registers: Vec<RegisterDef>,
    pub context_fields: Vec<ContextFieldDef>,
    pub context_len: usize,
    pub user_ops: Vec<String>,
    pub symbols: Vec<SlaSymbol>,
    pub arena: SlaArena,
    pub root_subtable_id: u32,
}

impl SlaSpec {
    /// Parse an inflated `PackedDecode` payload representing a `<sleigh>` root element,
    /// optionally skipping display-only print pieces when `exec_only` is `true`.
    pub(crate) fn parse_with_options(
        inflated: &[u8],
        exec_only: bool,
    ) -> Result<Self, SleighError> {
        let mut r = PackedReader::new(inflated);
        r.expect_element(ELEM_SLEIGH)?;

        let mut version = 0u32;
        let mut big_endian = false;
        let mut alignment = 1u32;
        let mut unique_base = 0u64;
        let mut unique_mask = 0u32;
        let mut max_delay = 0u32;
        let mut num_sections = 0u32;

        while let Some((aid, val)) = r.next_attr()? {
            match aid {
                ATTR_VERSION => version = val.as_u32()?,
                ATTR_BIGENDIAN => big_endian = val.as_bool()?,
                ATTR_ALIGN => alignment = val.as_u32()?.max(1),
                ATTR_UNIQBASE => unique_base = val.as_u64()?,
                ATTR_UNIQMASK => unique_mask = val.as_u32()?,
                ATTR_MAXDELAY => max_delay = val.as_u32()?,
                ATTR_NUMSECTIONS => num_sections = val.as_u32()?,
                _ => {}
            }
        }
        if version != 4 {
            return Err(SleighError::SlaFormat(format!(
                "unsupported .sla root version {version} (expected 4)"
            )));
        }

        let mut default_space_name = String::new();
        let mut parsed_spaces: Vec<RawSpaceDraft> = Vec::new();
        let mut symbols: Vec<SlaSymbol> = Vec::new();
        let mut arena = SlaArena::with_capacity_for_inflated(inflated.len(), exec_only);
        let mut user_op_pairs: Vec<(u32, String)> = Vec::new();

        while let Some(child) = r.peek_element()? {
            match child {
                ELEM_SOURCEFILES => {
                    let _opened = r.open_element()?;
                    r.skip_element_body(ELEM_SOURCEFILES)?;
                }
                ELEM_SPACES => {
                    r.expect_element(ELEM_SPACES)?;
                    while let Some((aid, val)) = r.next_attr()? {
                        if aid == ATTR_DEFAULTSPACE {
                            default_space_name = val.as_str()?.to_string();
                        }
                    }
                    while let Some(sc) = r.peek_element()? {
                        match sc {
                            ELEM_SPACE | ELEM_SPACE_OTHER | ELEM_SPACE_UNIQUE => {
                                parsed_spaces.push(parse_space(&mut r, sc)?);
                            }
                            other => {
                                let _opened = r.open_element()?;
                                r.skip_element_body(other)?;
                            }
                        }
                    }
                    r.close_element(ELEM_SPACES)?;
                }
                ELEM_SYMBOL_TABLE => {
                    parse_symbol_table(
                        &mut r,
                        &mut symbols,
                        &mut arena,
                        &mut user_op_pairs,
                        exec_only,
                    )?;
                }
                other => {
                    let _opened = r.open_element()?;
                    r.skip_element_body(other)?;
                }
            }
        }
        r.close_element(ELEM_SLEIGH)?;
        if !r.is_eof() {
            return Err(SleighError::SlaFormat(
                "trailing bytes after </sleigh> root element".to_string(),
            ));
        }

        let default_space_raw = parsed_spaces
            .iter()
            .find(|s| s.name == default_space_name)
            .map(|s| s.index)
            .ok_or_else(|| {
                SleighError::SlaFormat(format!(
                    "default space `{default_space_name}` not found in <spaces>"
                ))
            })?;

        let remap = |raw: u32| -> Result<AddressSpaceId, SleighError> {
            let swapped = if raw == default_space_raw {
                u32::from(DEFAULT_RAM_SPACE.0)
            } else if raw == 0 {
                default_space_raw
            } else {
                raw
            };
            let id = u16::try_from(swapped).map_err(|_err| {
                SleighError::UnsupportedSpec(format!("space index {swapped} exceeds u16"))
            })?;
            Ok(AddressSpaceId(id))
        };

        if parsed_spaces.len() > MAX_RAW_SPACES as usize {
            return Err(SleighError::SlaFormat(format!(
                "space count {} exceeds limit {MAX_RAW_SPACES}",
                parsed_spaces.len()
            )));
        }
        let max_raw_u32 = parsed_spaces
            .iter()
            .map(|s| s.index)
            .max()
            .unwrap_or(0)
            .max(default_space_raw);
        if max_raw_u32 >= MAX_RAW_SPACES {
            return Err(SleighError::SlaFormat(format!(
                "space index {max_raw_u32} exceeds limit {MAX_RAW_SPACES}"
            )));
        }
        let mut raw_spaces: Vec<Option<RawSpace>> = vec![None; (max_raw_u32 as usize) + 1];
        let mut spaces: Vec<SpaceDef> = Vec::with_capacity(parsed_spaces.len() + 1);

        // Implicit `const` space at raw index 0.
        let const_mapped = remap(0)?;
        raw_spaces[0] = Some(RawSpace {
            mapped_id: const_mapped,
            addr_bytes: 8,
            wordsize: 1,
        });
        spaces.push(SpaceDef {
            id: const_mapped,
            name: "const".to_string(),
            kind: AddressSpaceKind::Constant,
            addr_bytes: 8,
            wordsize: 1,
            is_default: false,
            big_endian,
        });

        let mut register_space_raw: Option<u32> = None;
        for draft in parsed_spaces {
            let is_default = draft.index == default_space_raw;
            let kind = match draft.elem_id {
                ELEM_SPACE_UNIQUE => AddressSpaceKind::Unique,
                ELEM_SPACE_OTHER => AddressSpaceKind::Other,
                _ => {
                    if is_default || draft.delay > 0 {
                        AddressSpaceKind::Ram
                    } else if draft.name.eq_ignore_ascii_case("register") {
                        AddressSpaceKind::Register
                    } else if !draft.physical {
                        AddressSpaceKind::Other
                    } else {
                        AddressSpaceKind::Register
                    }
                }
            };
            if kind == AddressSpaceKind::Register && register_space_raw.is_none() {
                register_space_raw = Some(draft.index);
            }
            let mapped_id = remap(draft.index)?;
            let addr_bytes = u8::try_from(draft.size).unwrap_or(8);
            let rs = RawSpace {
                mapped_id,
                addr_bytes,
                wordsize: draft.wordsize.max(1),
            };
            let idx = draft.index as usize;
            if idx < raw_spaces.len() {
                raw_spaces[idx] = Some(rs);
            }
            spaces.push(SpaceDef {
                id: mapped_id,
                name: draft.name,
                kind,
                addr_bytes,
                wordsize: draft.wordsize.max(1),
                is_default,
                big_endian: draft.big_endian,
            });
        }
        spaces.sort_by_key(|s| s.id);

        let mut registers = Vec::new();
        let mut context_fields = Vec::new();
        let mut context_len = 0usize;
        let mut root_subtable_id: Option<u32> = None;

        for (sid, sym) in symbols.iter().enumerate() {
            match &sym.kind {
                SymbolKind::Varnode {
                    raw_space,
                    offset,
                    size,
                } if sym.scope == 0 && Some(*raw_space) == register_space_raw && *size > 0 => {
                    registers.push(RegisterDef {
                        name: arena.str(sym.name).to_string(),
                        offset: *offset,
                        size: *size,
                    });
                }
                SymbolKind::Context {
                    varnode_id,
                    low,
                    high,
                    flow,
                    ..
                } => {
                    if let Some(vn_sym) = symbols.get(*varnode_id as usize)
                        && let SymbolKind::Varnode { size, .. } = vn_sym.kind
                    {
                        context_len = context_len.max(size as usize);
                    }
                    let end_byte = (usize::from(*high) / 8) + 1;
                    context_len = context_len.max(end_byte);
                    let def = ContextFieldDef {
                        name: arena.str(sym.name).to_string(),
                        low_bit: *low,
                        high_bit: *high,
                        noflow: !*flow,
                        default_value: 0,
                    };
                    if usize::from(*high) < MAX_CONTEXT_BYTES * 8 && def.width() <= 64 {
                        def.validate()?;
                        context_fields.push(def);
                    }
                }
                SymbolKind::Subtable { .. }
                    if sym.scope == 0 && arena.str(sym.name) == "instruction" =>
                {
                    root_subtable_id = Some(sid as u32);
                }
                _ => {}
            }
        }
        if context_len > MAX_CONTEXT_BYTES {
            return Err(SleighError::ContextTooWide {
                actual: context_len,
                max: MAX_CONTEXT_BYTES,
            });
        }
        let root_subtable_id = root_subtable_id.ok_or_else(|| {
            SleighError::SlaFormat("missing root `instruction` subtable symbol".to_string())
        })?;

        let max_uop_idx = user_op_pairs.iter().map(|&(idx, _)| idx).max();
        let max_uop = match max_uop_idx {
            Some(m) if m >= MAX_USER_OPS => {
                return Err(SleighError::SlaFormat(format!(
                    "userop index {m} exceeds limit {MAX_USER_OPS}"
                )));
            }
            Some(m) => (m as usize) + 1,
            None => 0,
        };
        let mut user_ops = vec![String::new(); max_uop];
        for (idx, name) in user_op_pairs {
            if let Some(slot) = user_ops.get_mut(idx as usize) {
                *slot = name;
            }
        }

        Ok(Self {
            big_endian,
            alignment,
            unique_base,
            unique_mask,
            max_delay,
            num_sections,
            raw_spaces,
            spaces,
            default_space_raw,
            registers,
            context_fields,
            context_len,
            user_ops,
            symbols,
            arena,
            root_subtable_id,
        })
    }

    pub(crate) fn raw_space(&self, idx: u32) -> Option<&RawSpace> {
        self.raw_spaces.get(idx as usize).and_then(Option::as_ref)
    }

    pub(crate) fn remap_space(&self, raw: u32) -> Option<AddressSpaceId> {
        self.raw_space(raw).map(|s| s.mapped_id)
    }

    pub(crate) fn const_space_mapped(&self) -> AddressSpaceId {
        self.raw_space(0).map_or(AddressSpaceId(1), |s| s.mapped_id)
    }

    /// Validates structural bounds and all arena references on a deserialized [`SlaSpec`].
    pub(crate) fn validate_limits(&self) -> Result<(), SleighError> {
        if self.raw_spaces.is_empty() || self.raw_spaces.len() > MAX_RAW_SPACES as usize {
            return Err(SleighError::Cache(format!(
                "cached raw_spaces length {} out of bounds",
                self.raw_spaces.len()
            )));
        }
        if self.spaces.len() > (MAX_RAW_SPACES as usize) + 1 {
            return Err(SleighError::Cache(format!(
                "cached spaces length {} exceeds limit",
                self.spaces.len()
            )));
        }
        if self.registers.len() > MAX_SYMBOLS as usize
            || self.context_fields.len() > MAX_SYMBOLS as usize
        {
            return Err(SleighError::Cache(
                "cached register or context_field list exceeds limit".to_string(),
            ));
        }
        for def in &self.context_fields {
            def.validate()?;
        }
        if self.user_ops.len() > MAX_USER_OPS as usize {
            return Err(SleighError::Cache(format!(
                "cached user_ops length {} exceeds limit {MAX_USER_OPS}",
                self.user_ops.len()
            )));
        }
        if self.symbols.len() > MAX_SYMBOLS as usize {
            return Err(SleighError::Cache(format!(
                "cached symbols length {} exceeds limit {MAX_SYMBOLS}",
                self.symbols.len()
            )));
        }
        if self.context_len > MAX_CONTEXT_BYTES {
            return Err(SleighError::ContextTooWide {
                actual: self.context_len,
                max: MAX_CONTEXT_BYTES,
            });
        }
        if (self.root_subtable_id as usize) >= self.symbols.len() {
            return Err(SleighError::Cache(format!(
                "cached root_subtable_id {} out of range ({})",
                self.root_subtable_id,
                self.symbols.len()
            )));
        }
        let mut av = self.arena.validate()?;
        let str_len = self.arena.strings.len();
        let fields_len = self.arena.fields.len();
        let names_len = self.arena.name_spans.len();
        let vals_len = self.arena.value_maps.len();
        let vars_len = self.arena.var_lists.len();
        let ctors_len = self.arena.constructors.len();
        let decs_len = self.arena.decisions.len();
        let mut total_names = 0usize;
        let mut total_vals = 0usize;
        let mut total_vars = 0usize;
        let mut total_ctors = 0usize;
        for sym in &self.symbols {
            if !sym.name.is_valid(&self.arena.strings, av.is_ascii) {
                return Err(SleighError::Cache(
                    "cached symbol name span out of bounds".to_string(),
                ));
            }
            add_span_len(
                &mut av.used_str_bytes,
                sym.name.len as usize,
                str_len,
                "cached string spans overlap beyond pool length",
            )?;
            let ok = match sym.kind {
                SymbolKind::Context { field_idx, .. } => (field_idx as usize) < fields_len,
                SymbolKind::Value { expr } => {
                    claim_unique(
                        expr,
                        &mut av.used_exprs,
                        "cached symbol arena reference out of bounds",
                        "cached PatExpr root is referenced more than once",
                    )?;
                    true
                }
                SymbolKind::Name { expr, names } => {
                    claim_unique(
                        expr,
                        &mut av.used_exprs,
                        "cached symbol arena reference out of bounds",
                        "cached PatExpr root is referenced more than once",
                    )?;
                    add_span_len(
                        &mut total_names,
                        names.len(),
                        names_len,
                        "cached Name symbol spans overlap beyond pool length",
                    )?;
                    names.is_valid(names_len)
                }
                SymbolKind::ValueMap { expr, values } => {
                    claim_unique(
                        expr,
                        &mut av.used_exprs,
                        "cached symbol arena reference out of bounds",
                        "cached PatExpr root is referenced more than once",
                    )?;
                    add_span_len(
                        &mut total_vals,
                        values.len(),
                        vals_len,
                        "cached ValueMap symbol spans overlap beyond pool length",
                    )?;
                    values.is_valid(vals_len)
                }
                SymbolKind::VarList { expr, varnode_ids } => {
                    claim_unique(
                        expr,
                        &mut av.used_exprs,
                        "cached symbol arena reference out of bounds",
                        "cached PatExpr root is referenced more than once",
                    )?;
                    add_span_len(
                        &mut total_vars,
                        varnode_ids.len(),
                        vars_len,
                        "cached VarList symbol spans overlap beyond pool length",
                    )?;
                    varnode_ids.is_valid(vars_len)
                }
                SymbolKind::Operand(op) => {
                    claim_opt_unique(
                        op.def_expr,
                        &mut av.used_exprs,
                        "cached symbol arena reference out of bounds",
                        "cached PatExpr root is referenced more than once",
                    )?;
                    true
                }
                SymbolKind::Subtable {
                    constructors,
                    decision,
                } => {
                    if constructors.len > MAX_SUBTABLE_CTORS {
                        return Err(SleighError::Cache(
                            "cached subtable constructor count exceeds limit".to_string(),
                        ));
                    }
                    add_span_len(
                        &mut total_ctors,
                        constructors.len(),
                        ctors_len,
                        "cached subtable constructor spans overlap beyond pool length",
                    )?;
                    constructors.is_valid(ctors_len) && valid_opt_idx(decision, decs_len)
                }
                SymbolKind::Empty
                | SymbolKind::UserOp
                | SymbolKind::Varnode { .. }
                | SymbolKind::Start
                | SymbolKind::End
                | SymbolKind::Next2
                | SymbolKind::Epsilon => true,
            };
            if !ok {
                return Err(SleighError::Cache(
                    "cached symbol arena reference out of bounds".to_string(),
                ));
            }
        }
        if !matches!(
            self.symbols[self.root_subtable_id as usize].kind,
            SymbolKind::Subtable { .. }
        ) {
            return Err(SleighError::Cache(
                "cached root_subtable_id is not a subtable symbol".to_string(),
            ));
        }
        Ok(())
    }
}

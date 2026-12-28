// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room pure-Rust C header (`.h`) parser for structs, unions, enums, typedefs,
//! bitfields, function pointers, and function prototypes.

use std::collections::BTreeMap;

use gndli_core::{FieldDef, ParamDef, ProgramTx, TypeDef, TypeId};

use crate::error::LoaderError;
use crate::type_archive::c_lexer::{TokKind, Token, hdr_err, lex_header, resolve_builtin_words};
use crate::type_archive::{
    ArchiveImportStats, DataModel, ExistingNameCache, ImportedPrototype, TypeArchiveFormat,
    TypeArchiveIndex, TypeArchiveOptions, align_up_u64, default_ptr_for_tx, sanitize_align,
};

/// Maximum recursive nesting depth for structs/declarators/expressions.
pub(crate) const MAX_PARSE_DEPTH: usize = 32;

#[derive(Clone, Debug, Default)]
pub(crate) struct DeclAttrs {
    pub(crate) packed: bool,
    pub(crate) noreturn: bool,
    pub(crate) aligned: Option<u32>,
    pub(crate) calling_conv: Option<String>,
}

pub(crate) struct ParsedParam {
    pub(crate) name: Option<String>,
    pub(crate) ty: TypeId,
}

pub(crate) struct ParsedDeclarator {
    pub(crate) name: Option<String>,
    pub(crate) ty: TypeId,
    pub(crate) fn_params: Option<Vec<ParsedParam>>,
    pub(crate) fn_variadic: bool,
    pub(crate) calling_conv: Option<String>,
}

pub(crate) struct BaseTypeSpec {
    pub(crate) ty: TypeId,
    pub(crate) attrs: DeclAttrs,
    is_typedef: bool,
}

pub(crate) struct Parser {
    pub(crate) tokens: Vec<Token>,
    pub(crate) pos: usize,
    pub(crate) constants: BTreeMap<String, i128>,
    pub(crate) model: DataModel,
    pub(crate) max_types: usize,
    pub(crate) max_diags: usize,
    pub(crate) names: ExistingNameCache,
    pub(crate) named_types: BTreeMap<String, TypeId>,
    pub(crate) prototypes: BTreeMap<String, ImportedPrototype>,
    pub(crate) stats: ArchiveImportStats,
    pub(crate) void_id: TypeId,
}

impl Parser {
    pub(crate) fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    pub(crate) fn peek_kind(&self) -> Option<&TokKind> {
        self.peek().map(|t| &t.kind)
    }

    pub(crate) fn cur_line(&self) -> usize {
        self.peek()
            .map_or_else(|| self.tokens.last().map_or(1, |t| t.line), |t| t.line)
    }

    pub(crate) fn bump(&mut self) -> Option<Token> {
        let tok = self.tokens.get(self.pos).cloned()?;
        self.pos += 1;
        Some(tok)
    }

    pub(crate) fn eat(&mut self, expected: &TokKind) -> bool {
        if self.peek_kind() == Some(expected) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    pub(crate) fn is_ident(&self, kw: &str) -> bool {
        matches!(self.peek_kind(), Some(TokKind::Ident(s)) if s == kw)
    }

    pub(crate) fn eat_ident(&mut self, kw: &str) -> bool {
        if self.is_ident(kw) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    pub(crate) fn next_ident(&mut self) -> Option<String> {
        match self.peek_kind() {
            Some(TokKind::Ident(s)) => {
                let out = s.clone();
                self.pos += 1;
                Some(out)
            }
            _ => None,
        }
    }

    pub(crate) fn expect(&mut self, expected: &TokKind, desc: &str) -> Result<(), LoaderError> {
        if self.eat(expected) {
            Ok(())
        } else {
            Err(hdr_err(self.cur_line(), format!("expected `{desc}`")))
        }
    }

    fn skip_balanced(&mut self, open: &TokKind, close: &TokKind) -> Result<(), LoaderError> {
        let start_line = self.cur_line();
        if !self.eat(open) {
            return Ok(());
        }
        let mut depth = 1usize;
        while let Some(tok) = self.bump() {
            if &tok.kind == open {
                depth += 1;
            } else if &tok.kind == close {
                depth -= 1;
                if depth == 0 {
                    return Ok(());
                }
            }
        }
        Err(hdr_err(start_line, "unclosed delimiter"))
    }

    pub(crate) fn consume_attributes(&mut self, attrs: &mut DeclAttrs) -> Result<(), LoaderError> {
        loop {
            if self.eat_ident("__attribute__") || self.eat_ident("__attribute") {
                if self.peek_kind() == Some(&TokKind::LParen) {
                    self.parse_gcc_attribute_parens(attrs)?;
                }
            } else if self.eat_ident("__declspec") {
                if self.eat(&TokKind::LParen) {
                    while let Some(kind) = self.peek_kind() {
                        if *kind == TokKind::RParen {
                            self.pos += 1;
                            break;
                        }
                        if self.eat_ident("noreturn") {
                            attrs.noreturn = true;
                        } else if self.eat_ident("align") && self.eat(&TokKind::LParen) {
                            if let Ok(v) = self.eval_const_expr(0) {
                                attrs.aligned = Some(sanitize_align(v as i32, 1));
                            }
                            let _close = self.eat(&TokKind::RParen);
                        } else {
                            let _tok = self.bump();
                        }
                    }
                }
            } else if self.eat_ident("__packed__") {
                attrs.packed = true;
            } else if self.eat_ident("_Noreturn") {
                attrs.noreturn = true;
            } else if self.eat_ident("__cdecl") {
                attrs.calling_conv = Some("__cdecl".to_string());
            } else if self.eat_ident("__stdcall")
                || self.eat_ident("WINAPI")
                || self.eat_ident("APIENTRY")
                || self.eat_ident("CALLBACK")
            {
                attrs.calling_conv = Some("__stdcall".to_string());
            } else if self.eat_ident("__fastcall") {
                attrs.calling_conv = Some("__fastcall".to_string());
            } else if self.eat_ident("__thiscall") {
                attrs.calling_conv = Some("__thiscall".to_string());
            } else if self.eat_ident("__extension__")
                || self.eat_ident("__THROW")
                || self.eat_ident("__THROWNL")
                || self.eat_ident("__LEAF")
            {
                continue;
            } else if self.eat_ident("__nonnull")
                || self.eat_ident("__asm__")
                || self.eat_ident("__asm")
            {
                if self.peek_kind() == Some(&TokKind::LParen) {
                    self.skip_balanced(&TokKind::LParen, &TokKind::RParen)?;
                }
            } else {
                break;
            }
        }
        Ok(())
    }

    fn parse_gcc_attribute_parens(&mut self, attrs: &mut DeclAttrs) -> Result<(), LoaderError> {
        let start_line = self.cur_line();
        self.expect(&TokKind::LParen, "(")?;
        let mut depth = 1usize;
        while depth > 0 {
            let Some(tok) = self.bump() else {
                return Err(hdr_err(start_line, "unterminated __attribute__(...)"));
            };
            match tok.kind {
                TokKind::LParen => depth += 1,
                TokKind::RParen => depth -= 1,
                TokKind::Ident(ref s) if matches!(s.as_str(), "packed" | "__packed__") => {
                    attrs.packed = true;
                }
                TokKind::Ident(ref s) if matches!(s.as_str(), "noreturn" | "__noreturn__") => {
                    attrs.noreturn = true;
                }
                TokKind::Ident(ref s) if matches!(s.as_str(), "aligned" | "__aligned__") => {
                    if self.eat(&TokKind::LParen) {
                        if let Ok(v) = self.eval_const_expr(0) {
                            attrs.aligned = Some(sanitize_align(v as i32, 1));
                        }
                        self.expect(&TokKind::RParen, ")")?;
                    }
                }
                TokKind::Ident(ref s) if matches!(s.as_str(), "stdcall" | "__stdcall__") => {
                    attrs.calling_conv = Some("__stdcall".to_string());
                }
                TokKind::Ident(ref s) if matches!(s.as_str(), "cdecl" | "__cdecl__") => {
                    attrs.calling_conv = Some("__cdecl".to_string());
                }
                TokKind::Ident(ref s) if matches!(s.as_str(), "fastcall" | "__fastcall__") => {
                    attrs.calling_conv = Some("__fastcall".to_string());
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn parse_all(&mut self, tx: &mut ProgramTx<'_>) -> Result<(), LoaderError> {
        let mut brace_depth = 0usize;
        while self.peek().is_some() {
            if self.eat(&TokKind::Semi) {
                continue;
            }
            if self.eat(&TokKind::RBrace) {
                if brace_depth == 0 {
                    return Err(hdr_err(self.cur_line(), "unexpected `}`"));
                }
                brace_depth -= 1;
                continue;
            }
            // Handle `extern "C" { ... }`.
            if self.is_ident("extern")
                && matches!(
                    self.tokens.get(self.pos + 1).map(|t| &t.kind),
                    Some(TokKind::StrLit)
                )
            {
                self.pos += 2;
                if self.eat(&TokKind::LBrace) {
                    brace_depth += 1;
                    continue;
                }
            }
            let saved = self.pos;
            if let Err(err) = self.parse_top_decl(tx, 0) {
                if self.pos == saved {
                    return Err(err);
                }
                let msg = err.to_string();
                if msg.contains("unclosed")
                    || msg.contains("unterminated")
                    || msg.contains("depth")
                    || msg.contains("division by zero")
                    || msg.contains("modulo by zero")
                    || msg.contains("negative array length")
                    || msg.contains("exceeds u64::MAX")
                    || msg.contains("invalid or overflowing integer")
                {
                    return Err(err);
                }
                self.stats.skipped_items += 1;
                self.stats.push_warn(self.max_diags, msg);
                self.recover_to_sync()?;
            }
        }
        if brace_depth != 0 {
            return Err(hdr_err(self.cur_line(), "unclosed `extern \"C\" {` block"));
        }
        Ok(())
    }

    fn recover_to_sync(&mut self) -> Result<(), LoaderError> {
        while let Some(kind) = self.peek_kind() {
            match kind {
                TokKind::Semi => {
                    self.pos += 1;
                    break;
                }
                TokKind::LBrace => {
                    self.skip_balanced(&TokKind::LBrace, &TokKind::RBrace)?;
                    break;
                }
                _ => self.pos += 1,
            }
        }
        Ok(())
    }

    fn parse_top_decl(&mut self, tx: &mut ProgramTx<'_>, depth: usize) -> Result<(), LoaderError> {
        if depth >= MAX_PARSE_DEPTH {
            return Err(hdr_err(
                self.cur_line(),
                "declaration nesting depth exceeds limit",
            ));
        }
        let base = self.parse_base_type(tx, depth)?;
        if self.eat(&TokKind::Semi) {
            return Ok(());
        }

        loop {
            let mut decl_attrs = base.attrs.clone();
            self.consume_attributes(&mut decl_attrs)?;
            let decl = self.parse_declarator(tx, base.ty, &mut decl_attrs, depth)?;
            self.consume_attributes(&mut decl_attrs)?;

            if base.is_typedef {
                if let Some(alias) = decl.name {
                    if let Some(&existing) = self.names.concrete.get(&alias) {
                        self.stats.types_reused += 1;
                        let _p = self.named_types.entry(alias).or_insert(existing);
                    } else if let Some(tid) = self.names.intern_tracked(
                        tx,
                        TypeDef::Typedef {
                            name: alias.clone(),
                            target: decl.ty,
                        },
                        &mut self.stats,
                        self.max_types,
                    )? {
                        self.stats.typedefs_defined += 1;
                        let _p = self.named_types.entry(alias).or_insert(tid);
                    }
                }
            } else if let Some(params) = decl.fn_params {
                if let Some(fn_name) = decl.name {
                    let param_defs: Vec<ParamDef> = params
                        .into_iter()
                        .map(|p| ParamDef {
                            name: p.name,
                            ty: p.ty,
                        })
                        .collect();
                    let cc = decl
                        .calling_conv
                        .or_else(|| decl_attrs.calling_conv.clone());
                    if let Some(proto_id) = self.names.intern_tracked(
                        tx,
                        TypeDef::FuncProto {
                            ret: decl.ty,
                            params: param_defs,
                            variadic: decl.fn_variadic,
                            calling_conv: cc.clone(),
                        },
                        &mut self.stats,
                        self.max_types,
                    )? && !self.prototypes.contains_key(&fn_name)
                    {
                        self.stats.prototypes_parsed += 1;
                        let _p = self.prototypes.insert(
                            fn_name.clone(),
                            ImportedPrototype {
                                name: fn_name,
                                type_id: proto_id,
                                variadic: decl.fn_variadic,
                                calling_conv: cc,
                                noreturn: decl_attrs.noreturn,
                            },
                        );
                    }
                }
                if self.peek_kind() == Some(&TokKind::LBrace) {
                    self.skip_balanced(&TokKind::LBrace, &TokKind::RBrace)?;
                    return Ok(());
                }
            } else if self.eat(&TokKind::Eq) {
                // Skip optional variable initializer until `,` or `;`.
                while let Some(kind) = self.peek_kind() {
                    if matches!(kind, TokKind::Comma | TokKind::Semi) {
                        break;
                    }
                    if *kind == TokKind::LBrace {
                        self.skip_balanced(&TokKind::LBrace, &TokKind::RBrace)?;
                    } else if *kind == TokKind::LParen {
                        self.skip_balanced(&TokKind::LParen, &TokKind::RParen)?;
                    } else {
                        self.pos += 1;
                    }
                }
            }

            if self.eat(&TokKind::Comma) {
                continue;
            }
            self.expect(&TokKind::Semi, ";")?;
            return Ok(());
        }
    }

    pub(crate) fn parse_base_type(
        &mut self,
        tx: &mut ProgramTx<'_>,
        depth: usize,
    ) -> Result<BaseTypeSpec, LoaderError> {
        let mut attrs = DeclAttrs::default();
        let mut is_typedef = false;
        let mut words: Vec<String> = Vec::new();
        let mut resolved: Option<TypeId> = None;

        loop {
            self.consume_attributes(&mut attrs)?;
            let Some(TokKind::Ident(ident)) = self.peek_kind().cloned() else {
                break;
            };
            match ident.as_str() {
                "typedef" => {
                    is_typedef = true;
                    self.pos += 1;
                }
                "extern" | "static" | "register" | "auto" | "inline" | "__inline"
                | "__inline__" | "const" | "__const" | "volatile" | "__volatile__" | "restrict"
                | "__restrict" | "__restrict__" | "_Thread_local" | "FAR" | "NEAR" | "IN"
                | "OUT" | "OPTIONAL" => {
                    self.pos += 1;
                }
                "struct" | "union" if resolved.is_none() && words.is_empty() => {
                    let is_union = ident == "union";
                    self.pos += 1;
                    resolved = Some(self.parse_aggregate(tx, is_union, &mut attrs, depth + 1)?);
                    break;
                }
                "enum" if resolved.is_none() && words.is_empty() => {
                    self.pos += 1;
                    resolved = Some(self.parse_enum(tx, depth + 1)?);
                    break;
                }
                "signed" | "unsigned" | "short" | "long" | "char" | "int" | "void" | "float"
                | "double" | "bool" | "_Bool" | "__int8" | "__int16" | "__int32" | "__int64"
                | "__int128" | "wchar_t"
                    if resolved.is_none() =>
                {
                    words.push(ident);
                    self.pos += 1;
                }
                _ if resolved.is_none() && words.is_empty() => {
                    if let Some(tid) = self.lookup_scalar_or_named(tx, &ident)? {
                        resolved = Some(tid);
                        self.pos += 1;
                    } else if matches!(
                        self.tokens.get(self.pos + 1).map(|t| &t.kind),
                        Some(TokKind::Ident(_) | TokKind::Star)
                    ) {
                        // Unknown typedef identifier acting as a type specifier (e.g. `FILE *`).
                        let slot = self.names.declare_aggregate_slot(
                            tx,
                            &ident,
                            false,
                            &mut self.stats,
                            self.max_types,
                        );
                        resolved = Some(slot.map_or(self.void_id, |s| s.id));
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
        self.consume_attributes(&mut attrs)?;

        let ty = if let Some(tid) = resolved {
            tid
        } else if !words.is_empty() {
            let def = resolve_builtin_words(&words, self.model).ok_or_else(|| {
                hdr_err(
                    self.cur_line(),
                    format!("invalid type spec `{}`", words.join(" ")),
                )
            })?;
            self.names
                .intern_tracked(tx, def, &mut self.stats, self.max_types)?
                .unwrap_or(self.void_id)
        } else {
            return Err(hdr_err(self.cur_line(), "expected type specifier"));
        };

        Ok(BaseTypeSpec {
            ty,
            attrs,
            is_typedef,
        })
    }

    fn lookup_scalar_or_named(
        &mut self,
        tx: &mut ProgramTx<'_>,
        ident: &str,
    ) -> Result<Option<TypeId>, LoaderError> {
        let builtin = match ident {
            "int8_t" | "i8" | "s8" | "INT8" | "__s8" => Some(TypeDef::Int {
                bits: 8,
                signed: true,
            }),
            "uint8_t" | "u8" | "byte" | "BYTE" | "UINT8" | "__u8" | "u_char" => {
                Some(TypeDef::Int {
                    bits: 8,
                    signed: false,
                })
            }
            "int16_t" | "i16" | "s16" | "INT16" | "__s16" => Some(TypeDef::Int {
                bits: 16,
                signed: true,
            }),
            "uint16_t" | "u16" | "WORD" | "UINT16" | "__u16" | "u_short" | "char16_t" => {
                Some(TypeDef::Int {
                    bits: 16,
                    signed: false,
                })
            }
            "int32_t" | "i32" | "s32" | "INT32" | "LONG" | "BOOL" | "__s32" => Some(TypeDef::Int {
                bits: 32,
                signed: true,
            }),
            "uint32_t" | "u32" | "DWORD" | "UINT" | "UINT32" | "ULONG" | "__u32" | "u_int"
            | "char32_t" => Some(TypeDef::Int {
                bits: 32,
                signed: false,
            }),
            "int64_t" | "i64" | "s64" | "INT64" | "LONGLONG" | "intmax_t" | "__s64" => {
                Some(TypeDef::Int {
                    bits: 64,
                    signed: true,
                })
            }
            "uint64_t" | "u64" | "QWORD" | "UINT64" | "ULONGLONG" | "uintmax_t" | "__u64" => {
                Some(TypeDef::Int {
                    bits: 64,
                    signed: false,
                })
            }
            "size_t" | "uintptr_t" | "usize" | "SIZE_T" | "ULONG_PTR" | "DWORD_PTR" => {
                Some(TypeDef::Int {
                    bits: self.model.pointer_bytes * 8,
                    signed: false,
                })
            }
            "ssize_t" | "intptr_t" | "ptrdiff_t" | "isize" | "SSIZE_T" | "LONG_PTR" => {
                Some(TypeDef::Int {
                    bits: self.model.pointer_bytes * 8,
                    signed: true,
                })
            }
            "int128_t" | "i128" => Some(TypeDef::Int {
                bits: 128,
                signed: true,
            }),
            "uint128_t" | "u128" => Some(TypeDef::Int {
                bits: 128,
                signed: false,
            }),
            "f32" => Some(TypeDef::Float { bits: 32 }),
            "f64" => Some(TypeDef::Float { bits: 64 }),
            "PVOID" | "LPVOID" | "HANDLE" | "HMODULE" | "HWND" => {
                let id = self
                    .names
                    .intern_tracked(
                        tx,
                        TypeDef::Pointer {
                            pointee: self.void_id,
                            size: self.model.pointer_bytes,
                        },
                        &mut self.stats,
                        self.max_types,
                    )?
                    .unwrap_or(self.void_id);
                return Ok(Some(id));
            }
            "LPCSTR" | "LPSTR" | "PSTR" | "PCSTR" => {
                let ch = self
                    .names
                    .intern_tracked(
                        tx,
                        TypeDef::Int {
                            bits: 8,
                            signed: true,
                        },
                        &mut self.stats,
                        self.max_types,
                    )?
                    .unwrap_or(self.void_id);
                let id = self
                    .names
                    .intern_tracked(
                        tx,
                        TypeDef::Pointer {
                            pointee: ch,
                            size: self.model.pointer_bytes,
                        },
                        &mut self.stats,
                        self.max_types,
                    )?
                    .unwrap_or(self.void_id);
                return Ok(Some(id));
            }
            _ => None,
        };
        if let Some(def) = builtin {
            return Ok(Some(
                self.names
                    .intern_tracked(tx, def, &mut self.stats, self.max_types)?
                    .unwrap_or(self.void_id),
            ));
        }
        Ok(self.names.lookup(ident))
    }

    fn parse_aggregate(
        &mut self,
        tx: &mut ProgramTx<'_>,
        is_union: bool,
        attrs: &mut DeclAttrs,
        depth: usize,
    ) -> Result<TypeId, LoaderError> {
        if depth >= MAX_PARSE_DEPTH {
            return Err(hdr_err(
                self.cur_line(),
                "aggregate nesting depth exceeds limit",
            ));
        }
        self.consume_attributes(attrs)?;
        let raw_name = self.next_ident();
        let has_body = self.peek_kind() == Some(&TokKind::LBrace);

        // Anonymous structs/unions cannot reference themselves by tag in C; parse their body and
        // structurally intern them with an empty name so distinct headers never collide while
        // identical re-imports remain idempotent.
        let named_slot = if let Some(ref name) = raw_name {
            let Some(slot) = self.names.declare_aggregate_slot(
                tx,
                name,
                is_union,
                &mut self.stats,
                self.max_types,
            ) else {
                if has_body {
                    self.skip_balanced(&TokKind::LBrace, &TokKind::RBrace)?;
                }
                return Ok(self.void_id);
            };
            let _p = self.named_types.entry(name.clone()).or_insert(slot.id);
            if !has_body {
                return Ok(slot.id);
            }
            if slot.already_concrete {
                self.skip_balanced(&TokKind::LBrace, &TokKind::RBrace)?;
                self.consume_attributes(attrs)?;
                return Ok(slot.id);
            }
            Some(NamedAggregateSlot {
                name: name.clone(),
                id: slot.id,
            })
        } else {
            if !has_body {
                return Err(hdr_err(self.cur_line(), "anonymous aggregate missing body"));
            }
            None
        };

        self.expect(&TokKind::LBrace, "{")?;
        let mut raw_fields: Vec<PendingField> = Vec::new();
        while !self.eat(&TokKind::RBrace) {
            if self.peek().is_none() {
                return Err(hdr_err(self.cur_line(), "unclosed struct/union body"));
            }
            if self.eat(&TokKind::Semi) {
                continue;
            }
            let fbase = self.parse_base_type(tx, depth + 1)?;
            if self.eat(&TokKind::Semi) {
                raw_fields.push(PendingField {
                    name: String::new(),
                    ty: fbase.ty,
                    bit_width: None,
                    align_override: fbase.attrs.aligned,
                });
                continue;
            }
            loop {
                let mut fattrs = fbase.attrs.clone();
                let decl = if self.peek_kind() == Some(&TokKind::Colon) {
                    ParsedDeclarator {
                        name: None,
                        ty: fbase.ty,
                        fn_params: None,
                        fn_variadic: false,
                        calling_conv: None,
                    }
                } else {
                    self.parse_declarator(tx, fbase.ty, &mut fattrs, depth + 1)?
                };
                let bit_width = if self.eat(&TokKind::Colon) {
                    let w = self.eval_const_expr(0)?.clamp(0, 64) as u32;
                    Some(w)
                } else {
                    None
                };
                self.consume_attributes(&mut fattrs)?;
                raw_fields.push(PendingField {
                    name: decl.name.unwrap_or_default(),
                    ty: decl.ty,
                    bit_width,
                    align_override: fattrs.aligned,
                });
                if !self.eat(&TokKind::Comma) {
                    break;
                }
            }
            self.expect(&TokKind::Semi, ";")?;
        }
        self.consume_attributes(attrs)?;

        let mut fields = Vec::with_capacity(raw_fields.len());
        let mut cur_offset = 0u64;
        let mut cur_bit_offset = 0u32;
        let mut max_size = 0u64;
        let mut max_align = attrs.aligned.unwrap_or(1);

        for pf in raw_fields {
            let fsize = match tx.snapshot().types.size_of(pf.ty) {
                Ok(Some(s)) => s,
                Ok(None) => 0,
                Err(_err) => 0,
            };
            let raw_align =
                pf.align_override
                    .unwrap_or_else(|| match tx.snapshot().types.align_of(pf.ty) {
                        Ok(Some(a)) => a,
                        Ok(None) => 1,
                        Err(_err) => 1,
                    });
            let falign = if attrs.packed { 1 } else { raw_align.max(1) };
            max_align = max_align.max(falign);

            if is_union {
                let fty = if let Some(bw) = pf.bit_width.filter(|&w| w > 0) {
                    self.names
                        .intern_tracked(
                            tx,
                            TypeDef::Int {
                                bits: bw,
                                signed: false,
                            },
                            &mut self.stats,
                            self.max_types,
                        )?
                        .unwrap_or(pf.ty)
                } else {
                    pf.ty
                };
                max_size = max_size.max(fsize);
                fields.push(FieldDef {
                    name: pf.name,
                    offset: 0,
                    ty: fty,
                });
            } else if let Some(bw) = pf.bit_width {
                if bw == 0 {
                    cur_offset = cur_offset.saturating_add(u64::from(cur_bit_offset.div_ceil(8)));
                    cur_bit_offset = 0;
                    cur_offset = align_up_u64(cur_offset, u64::from(falign));
                    continue;
                }
                let unit_bits = ((fsize.max(1) as u32).saturating_mul(8)).min(64);
                if cur_bit_offset + bw > unit_bits && !attrs.packed {
                    let flushed = cur_offset.saturating_add(u64::from(cur_bit_offset.div_ceil(8)));
                    cur_offset = align_up_u64(flushed, u64::from(falign));
                    cur_bit_offset = 0;
                }
                let byte_off = cur_offset.saturating_add(u64::from(cur_bit_offset / 8));
                let fty = self
                    .names
                    .intern_tracked(
                        tx,
                        TypeDef::Int {
                            bits: bw.clamp(1, 64),
                            signed: false,
                        },
                        &mut self.stats,
                        self.max_types,
                    )?
                    .unwrap_or(pf.ty);
                fields.push(FieldDef {
                    name: pf.name,
                    offset: byte_off,
                    ty: fty,
                });
                cur_bit_offset = cur_bit_offset.saturating_add(bw);
            } else {
                if cur_bit_offset > 0 {
                    cur_offset = cur_offset.saturating_add(u64::from(cur_bit_offset.div_ceil(8)));
                    cur_bit_offset = 0;
                }
                let off = align_up_u64(cur_offset, u64::from(falign));
                fields.push(FieldDef {
                    name: pf.name,
                    offset: off,
                    ty: pf.ty,
                });
                cur_offset = off.saturating_add(fsize);
            }
        }
        if cur_bit_offset > 0 {
            cur_offset = cur_offset.saturating_add(u64::from(cur_bit_offset.div_ceil(8)));
        }

        let eff_align = sanitize_align(max_align as i32, 1);
        let raw_total = if is_union { max_size } else { cur_offset };
        let eff_size = align_up_u64(raw_total, u64::from(eff_align));

        if let Some(NamedAggregateSlot { name, id: slot_id }) = named_slot {
            if is_union {
                tx.define_union(slot_id, fields, eff_size, eff_align)?;
                self.stats.unions_defined += 1;
            } else {
                tx.define_struct(slot_id, fields, eff_size, eff_align, attrs.packed)?;
                self.stats.structs_defined += 1;
            }
            self.names.mark_concrete(tx, &name, slot_id);
            Ok(slot_id)
        } else {
            let def = if is_union {
                TypeDef::Union {
                    name: String::new(),
                    fields,
                    size: eff_size,
                    align: eff_align,
                }
            } else {
                TypeDef::Struct {
                    name: String::new(),
                    fields,
                    size: eff_size,
                    align: eff_align,
                    is_packed: attrs.packed,
                }
            };
            let before = self.stats.types_interned;
            let Some(tid) = self
                .names
                .intern_tracked(tx, def, &mut self.stats, self.max_types)?
            else {
                return Ok(self.void_id);
            };
            if self.stats.types_interned > before {
                if is_union {
                    self.stats.unions_defined += 1;
                } else {
                    self.stats.structs_defined += 1;
                }
            }
            Ok(tid)
        }
    }

    fn parse_enum(&mut self, tx: &mut ProgramTx<'_>, depth: usize) -> Result<TypeId, LoaderError> {
        if depth >= MAX_PARSE_DEPTH {
            return Err(hdr_err(self.cur_line(), "enum nesting depth exceeds limit"));
        }
        let name = self.next_ident().unwrap_or_default();
        if self.peek_kind() != Some(&TokKind::LBrace) {
            if !name.is_empty()
                && let Some(existing) = self.names.lookup(&name)
            {
                return Ok(existing);
            }
            return Ok(self
                .names
                .intern_tracked(
                    tx,
                    TypeDef::Int {
                        bits: 32,
                        signed: true,
                    },
                    &mut self.stats,
                    self.max_types,
                )?
                .unwrap_or(self.void_id));
        }

        self.expect(&TokKind::LBrace, "{")?;
        let mut variants = Vec::new();
        let mut next_val = 0i128;
        let mut has_neg = false;
        let mut needs_64 = false;
        while !self.eat(&TokKind::RBrace) {
            if self.peek().is_none() {
                return Err(hdr_err(self.cur_line(), "unclosed enum body"));
            }
            let Some(vname) = self.next_ident() else {
                return Err(hdr_err(self.cur_line(), "expected enumerator name"));
            };
            let val = if self.eat(&TokKind::Eq) {
                self.eval_const_expr(0)?
            } else {
                next_val
            };
            if val < 0 {
                has_neg = true;
            }
            if val > i128::from(u32::MAX) || val < i128::from(i32::MIN) {
                needs_64 = true;
            }
            let _c = self.constants.insert(vname.clone(), val);
            variants.push((vname, val));
            next_val = val.wrapping_add(1);
            let _comma = self.eat(&TokKind::Comma);
        }

        if !name.is_empty()
            && let Some(&existing) = self.names.concrete.get(&name)
        {
            self.stats.types_reused += 1;
            let _p = self.named_types.entry(name).or_insert(existing);
            return Ok(existing);
        }
        let repr_bits = if needs_64 { 64 } else { 32 };
        let def = TypeDef::Enum {
            name: name.clone(),
            repr_bits,
            signed: has_neg,
            variants,
        };
        let before = self.stats.types_interned;
        let Some(tid) = self
            .names
            .intern_tracked(tx, def, &mut self.stats, self.max_types)?
        else {
            return Ok(self.void_id);
        };
        if self.stats.types_interned > before {
            self.stats.enums_defined += 1;
        }
        if !name.is_empty() {
            let _p = self.named_types.entry(name).or_insert(tid);
        }
        Ok(tid)
    }
}

struct NamedAggregateSlot {
    name: String,
    id: TypeId,
}

struct PendingField {
    name: String,
    ty: TypeId,
    bit_width: Option<u32>,
    align_override: Option<u32>,
}

pub(crate) fn parse_and_import_c_header(
    tx: &mut ProgramTx<'_>,
    source: &str,
    options: &TypeArchiveOptions,
) -> Result<TypeArchiveIndex, LoaderError> {
    if source.trim().is_empty() {
        return Err(LoaderError::EmptyInput);
    }
    let lexed = lex_header(source)?;
    let ptr = default_ptr_for_tx(tx);
    let model = options.data_model.unwrap_or_else(|| {
        DataModel::for_target_with_ptr(crate::recipe::BinaryFormat::Unknown, ptr)
    });
    let mut stats = ArchiveImportStats::new(TypeArchiveFormat::CHeader, model);
    let mut names = ExistingNameCache::from_tx(tx);
    let void_id = names
        .intern_tracked(tx, TypeDef::Void, &mut stats, options.max_types)?
        .ok_or_else(|| LoaderError::TypeArchive("max_types budget too small".to_string()))?;

    let mut parser = Parser {
        tokens: lexed.tokens,
        pos: 0,
        constants: lexed.defines,
        model,
        max_types: options.max_types,
        max_diags: options.max_diagnostics,
        names,
        named_types: BTreeMap::new(),
        prototypes: BTreeMap::new(),
        stats,
        void_id,
    };
    parser.parse_all(tx)?;

    Ok(TypeArchiveIndex {
        stats: parser.stats,
        named_types: parser.named_types,
        prototypes: parser.prototypes,
    })
}

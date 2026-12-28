// SPDX-License-Identifier: MIT OR Apache-2.0
//! C header declarator, function-pointer, parameter-list, and constant-expression parsing.

use gndli_core::{ParamDef, ProgramTx, TypeDef, TypeId};

use crate::error::LoaderError;
use crate::type_archive::c_header::{
    DeclAttrs, MAX_PARSE_DEPTH, ParsedDeclarator, ParsedParam, Parser,
};
use crate::type_archive::c_lexer::{TokKind, Token, hdr_err};

impl Parser {
    pub(crate) fn parse_declarator(
        &mut self,
        tx: &mut ProgramTx<'_>,
        base_ty: TypeId,
        attrs: &mut DeclAttrs,
        depth: usize,
    ) -> Result<ParsedDeclarator, LoaderError> {
        if depth >= MAX_PARSE_DEPTH {
            return Err(hdr_err(
                self.cur_line(),
                "declarator nesting depth exceeds limit",
            ));
        }
        let mut ty = self.consume_pointers(tx, base_ty, attrs)?;
        let mut calling_conv = attrs.calling_conv.clone();

        // Function pointer declarator: `(*name)(params...)` or `(__stdcall *name)(params...)`.
        if self.peek_kind() == Some(&TokKind::LParen) && self.looks_like_fn_ptr() {
            self.pos += 1;
            self.consume_attributes(attrs)?;
            let mut ptr_count = 0usize;
            while self.eat(&TokKind::Star) {
                ptr_count += 1;
                self.skip_ptr_quals(attrs)?;
            }
            if attrs.calling_conv.is_some() {
                calling_conv = attrs.calling_conv.clone();
            }
            let name = self.next_ident();
            let mut inner_dims = Vec::new();
            while self.eat(&TokKind::LBracket) {
                let len = self.parse_array_len()?;
                inner_dims.push(len);
            }
            self.expect(&TokKind::RParen, ")")?;
            let plist = self.parse_param_list(tx, depth + 1)?;
            let proto = self
                .names
                .intern_tracked(
                    tx,
                    TypeDef::FuncProto {
                        ret: ty,
                        params: plist
                            .params
                            .into_iter()
                            .map(|p| ParamDef {
                                name: p.name,
                                ty: p.ty,
                            })
                            .collect(),
                        variadic: plist.variadic,
                        calling_conv: calling_conv.clone(),
                    },
                    &mut self.stats,
                    self.max_types,
                )?
                .unwrap_or(self.void_id);
            let mut fn_ty = proto;
            for _ in 0..ptr_count.max(1) {
                fn_ty = self
                    .names
                    .intern_tracked(
                        tx,
                        TypeDef::Pointer {
                            pointee: fn_ty,
                            size: self.model.pointer_bytes,
                        },
                        &mut self.stats,
                        self.max_types,
                    )?
                    .unwrap_or(self.void_id);
            }
            for dim in inner_dims.into_iter().rev() {
                fn_ty = self
                    .names
                    .intern_tracked(
                        tx,
                        TypeDef::Array {
                            elem: fn_ty,
                            len: dim,
                        },
                        &mut self.stats,
                        self.max_types,
                    )?
                    .unwrap_or(self.void_id);
            }
            return Ok(ParsedDeclarator {
                name,
                ty: fn_ty,
                fn_params: None,
                fn_variadic: false,
                calling_conv,
            });
        }

        self.consume_attributes(attrs)?;
        if attrs.calling_conv.is_some() {
            calling_conv = attrs.calling_conv.clone();
        }
        let name = self.next_ident();
        let mut dims = Vec::new();
        while self.eat(&TokKind::LBracket) {
            dims.push(self.parse_array_len()?);
        }
        for dim in dims.into_iter().rev() {
            ty = self
                .names
                .intern_tracked(
                    tx,
                    TypeDef::Array { elem: ty, len: dim },
                    &mut self.stats,
                    self.max_types,
                )?
                .unwrap_or(self.void_id);
        }

        if self.peek_kind() == Some(&TokKind::LParen) {
            let plist = self.parse_param_list(tx, depth + 1)?;
            return Ok(ParsedDeclarator {
                name,
                ty,
                fn_params: Some(plist.params),
                fn_variadic: plist.variadic,
                calling_conv,
            });
        }

        Ok(ParsedDeclarator {
            name,
            ty,
            fn_params: None,
            fn_variadic: false,
            calling_conv,
        })
    }

    fn looks_like_fn_ptr(&self) -> bool {
        let mut k = self.pos + 1;
        while let Some(tok) = self.tokens.get(k) {
            match &tok.kind {
                TokKind::Star => return true,
                TokKind::Ident(s)
                    if matches!(
                        s.as_str(),
                        "__cdecl"
                            | "__stdcall"
                            | "__fastcall"
                            | "__thiscall"
                            | "WINAPI"
                            | "APIENTRY"
                            | "CALLBACK"
                            | "const"
                            | "volatile"
                            | "restrict"
                            | "__restrict"
                    ) =>
                {
                    k += 1;
                }
                _ => return false,
            }
        }
        false
    }

    fn consume_pointers(
        &mut self,
        tx: &mut ProgramTx<'_>,
        mut ty: TypeId,
        attrs: &mut DeclAttrs,
    ) -> Result<TypeId, LoaderError> {
        while self.eat(&TokKind::Star) {
            ty = self
                .names
                .intern_tracked(
                    tx,
                    TypeDef::Pointer {
                        pointee: ty,
                        size: self.model.pointer_bytes,
                    },
                    &mut self.stats,
                    self.max_types,
                )?
                .unwrap_or(self.void_id);
            self.skip_ptr_quals(attrs)?;
        }
        Ok(ty)
    }

    fn skip_ptr_quals(&mut self, attrs: &mut DeclAttrs) -> Result<(), LoaderError> {
        loop {
            self.consume_attributes(attrs)?;
            if self.eat_ident("const")
                || self.eat_ident("__const")
                || self.eat_ident("volatile")
                || self.eat_ident("restrict")
                || self.eat_ident("__restrict")
                || self.eat_ident("__restrict__")
                || self.eat_ident("_Nonnull")
                || self.eat_ident("_Nullable")
            {
                continue;
            }
            break;
        }
        Ok(())
    }

    fn parse_array_len(&mut self) -> Result<u64, LoaderError> {
        if self.eat(&TokKind::RBracket) {
            return Ok(0);
        }
        let line = self.cur_line();
        let val = self.eval_const_expr(0)?;
        self.expect(&TokKind::RBracket, "]")?;
        if val < 0 {
            return Err(hdr_err(line, format!("negative array length {val}")));
        }
        u64::try_from(val)
            .map_err(|_err| hdr_err(line, format!("array length {val} exceeds u64::MAX")))
    }

    fn parse_param_list(
        &mut self,
        tx: &mut ProgramTx<'_>,
        depth: usize,
    ) -> Result<ParamList, LoaderError> {
        self.expect(&TokKind::LParen, "(")?;
        let mut params = Vec::new();
        let mut variadic = false;
        if self.eat(&TokKind::RParen) {
            return Ok(ParamList { params, variadic });
        }
        // `(void)` means zero parameters.
        if self.is_ident("void")
            && matches!(
                self.tokens.get(self.pos + 1).map(|t| &t.kind),
                Some(TokKind::RParen)
            )
        {
            self.pos += 2;
            return Ok(ParamList { params, variadic });
        }
        while !self.eat(&TokKind::RParen) {
            if self.peek().is_none() {
                return Err(hdr_err(self.cur_line(), "unclosed parameter list"));
            }
            if self.eat(&TokKind::Ellipsis) {
                variadic = true;
                self.expect(&TokKind::RParen, ")")?;
                break;
            }
            let pbase = self.parse_base_type(tx, depth + 1)?;
            let mut pattrs = pbase.attrs.clone();
            let decl = self.parse_declarator(tx, pbase.ty, &mut pattrs, depth + 1)?;
            // Array parameters decay to pointers in C function prototypes.
            let decayed = match tx.snapshot().types.get(decl.ty) {
                Some(TypeDef::Array { elem, .. }) => self
                    .names
                    .intern_tracked(
                        tx,
                        TypeDef::Pointer {
                            pointee: *elem,
                            size: self.model.pointer_bytes,
                        },
                        &mut self.stats,
                        self.max_types,
                    )?
                    .unwrap_or(decl.ty),
                _ => decl.ty,
            };
            params.push(ParsedParam {
                name: decl.name,
                ty: decayed,
            });
            if !self.eat(&TokKind::Comma) {
                self.expect(&TokKind::RParen, ")")?;
                break;
            }
        }
        Ok(ParamList { params, variadic })
    }

    pub(crate) fn eval_const_expr(&mut self, depth: usize) -> Result<i128, LoaderError> {
        self.eval_bitor(depth)
    }

    fn eval_bitor(&mut self, depth: usize) -> Result<i128, LoaderError> {
        let mut lhs = self.eval_bitxor(depth)?;
        while self.eat(&TokKind::Pipe) {
            lhs |= self.eval_bitxor(depth)?;
        }
        Ok(lhs)
    }

    fn eval_bitxor(&mut self, depth: usize) -> Result<i128, LoaderError> {
        let mut lhs = self.eval_bitand(depth)?;
        while self.eat(&TokKind::Caret) {
            lhs ^= self.eval_bitand(depth)?;
        }
        Ok(lhs)
    }

    fn eval_bitand(&mut self, depth: usize) -> Result<i128, LoaderError> {
        let mut lhs = self.eval_shift(depth)?;
        while self.eat(&TokKind::Amp) {
            lhs &= self.eval_shift(depth)?;
        }
        Ok(lhs)
    }

    fn eval_shift(&mut self, depth: usize) -> Result<i128, LoaderError> {
        let mut lhs = self.eval_add(depth)?;
        loop {
            if self.eat(&TokKind::Shl) {
                let rhs = self.eval_add(depth)?;
                lhs = lhs.wrapping_shl((rhs & 0x7f) as u32);
            } else if self.eat(&TokKind::Shr) {
                let rhs = self.eval_add(depth)?;
                lhs = lhs.wrapping_shr((rhs & 0x7f) as u32);
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn eval_add(&mut self, depth: usize) -> Result<i128, LoaderError> {
        let mut lhs = self.eval_mul(depth)?;
        loop {
            if self.eat(&TokKind::Plus) {
                lhs = lhs.wrapping_add(self.eval_mul(depth)?);
            } else if self.eat(&TokKind::Minus) {
                lhs = lhs.wrapping_sub(self.eval_mul(depth)?);
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn eval_mul(&mut self, depth: usize) -> Result<i128, LoaderError> {
        let mut lhs = self.eval_unary(depth)?;
        loop {
            if self.eat(&TokKind::Star) {
                lhs = lhs.wrapping_mul(self.eval_unary(depth)?);
            } else if self.eat(&TokKind::Slash) {
                let line = self.cur_line();
                let rhs = self.eval_unary(depth)?;
                if rhs == 0 {
                    return Err(hdr_err(line, "division by zero in constant expression"));
                }
                lhs = lhs.wrapping_div(rhs);
            } else if self.eat(&TokKind::Percent) {
                let line = self.cur_line();
                let rhs = self.eval_unary(depth)?;
                if rhs == 0 {
                    return Err(hdr_err(line, "modulo by zero in constant expression"));
                }
                lhs = lhs.wrapping_rem(rhs);
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn eval_unary(&mut self, depth: usize) -> Result<i128, LoaderError> {
        if depth >= MAX_PARSE_DEPTH {
            return Err(hdr_err(
                self.cur_line(),
                "constant expression depth exceeds limit",
            ));
        }
        if self.eat(&TokKind::Plus) {
            self.eval_unary(depth + 1)
        } else if self.eat(&TokKind::Minus) {
            Ok(self.eval_unary(depth + 1)?.wrapping_neg())
        } else if self.eat(&TokKind::Tilde) {
            Ok(!self.eval_unary(depth + 1)?)
        } else if self.eat(&TokKind::Bang) {
            Ok(i128::from(self.eval_unary(depth + 1)? == 0))
        } else if self.eat(&TokKind::LParen) {
            let v = self.eval_const_expr(depth + 1)?;
            self.expect(&TokKind::RParen, ")")?;
            Ok(v)
        } else {
            match self.bump() {
                Some(Token {
                    kind: TokKind::Int(v) | TokKind::CharLit(v),
                    ..
                }) => Ok(v),
                Some(Token {
                    kind: TokKind::Ident(name),
                    line,
                }) => self
                    .constants
                    .get(&name)
                    .copied()
                    .ok_or_else(|| hdr_err(line, format!("unknown constant `{name}`"))),
                _ => Err(hdr_err(
                    self.cur_line(),
                    "expected constant integer expression",
                )),
            }
        }
    }
}

struct ParamList {
    params: Vec<ParsedParam>,
    variadic: bool,
}

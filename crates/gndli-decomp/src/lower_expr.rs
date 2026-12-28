//! Pure-expression, condition, and binary/unary lowering for [`LowerCtx`].

use std::collections::BTreeSet;

use gndli_core::Address;
use gndli_ir::{BinaryOp, CastKind, ExprId, PureExpr, UnaryOp, ValueId, ValueOrigin};

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstType, AstUnaryOp, read_ro_c_string, sanitize_c_ident,
};
use crate::export_rodata::is_mapping_symbol;
use crate::lower_ast::{LowerCtx, MAX_LOWER_DEPTH};
use crate::lower_float::{as_float_bits, float_to_int_bits, lower_bitnot_expr, lower_cast_expr};
use crate::mirror::{CondAtom, CondExpr, VarKey};

pub(crate) struct BinSpec {
    pub(crate) op: BinaryOp,
    pub(crate) bits: u16,
    pub(crate) lhs: ExprId,
    pub(crate) rhs: ExprId,
}

impl LowerCtx<'_> {
    pub(crate) fn lower_cond(&self, cond: &CondExpr, depth: usize) -> AstExpr {
        if depth > MAX_LOWER_DEPTH {
            return AstExpr::bool_lit(false, None);
        }
        match cond {
            CondExpr::Const(b) => AstExpr::bool_lit(*b, None),
            CondExpr::Atom(CondAtom(id)) => {
                self.lower_expr(ExprId(*id), None, 0, &mut BTreeSet::new())
            }
            CondExpr::EqConst { var, value } => {
                let lhs = self.lower_var_key(*var);
                let rhs =
                    AstExpr::new(AstExprKind::IntLit(*value), lhs.ty.clone(), lhs.origin_addr);
                AstExpr::new(
                    AstExprKind::Binary {
                        op: AstBinaryOp::Eq,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    },
                    AstType::Bool,
                    None,
                )
            }
            CondExpr::LtConst { var, value, signed } => {
                let mut lhs = self.lower_var_key(*var);
                let bits = if lhs.ty.is_ptr() {
                    self.abi.ptr_bits.max(8)
                } else {
                    lhs.ty.bit_width().max(8)
                };
                let cmp_ty = AstType::Int {
                    bits,
                    signed: *signed,
                };
                if matches!(lhs.ty, AstType::Int { signed: ls, .. } if ls != *signed)
                    || matches!(lhs.ty, AstType::Unknown { .. })
                    || (*signed && lhs.ty.is_ptr())
                {
                    let addr = lhs.origin_addr;
                    lhs = AstExpr::new(
                        AstExprKind::Cast {
                            target: cmp_ty.clone(),
                            expr: Box::new(lhs),
                        },
                        cmp_ty.clone(),
                        addr,
                    );
                }
                let rhs = AstExpr::new(AstExprKind::IntLit(*value), cmp_ty, lhs.origin_addr);
                AstExpr::new(
                    AstExprKind::Binary {
                        op: AstBinaryOp::Lt,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    },
                    AstType::Bool,
                    None,
                )
            }
            CondExpr::Not(inner) => AstExpr::new(
                AstExprKind::Unary {
                    op: AstUnaryOp::LogNot,
                    arg: Box::new(self.lower_cond(inner, depth + 1)),
                },
                AstType::Bool,
                None,
            ),
            CondExpr::And(l, r) => AstExpr::new(
                AstExprKind::Binary {
                    op: AstBinaryOp::LogAnd,
                    lhs: Box::new(self.lower_cond(l, depth + 1)),
                    rhs: Box::new(self.lower_cond(r, depth + 1)),
                },
                AstType::Bool,
                None,
            ),
            CondExpr::Or(l, r) => AstExpr::new(
                AstExprKind::Binary {
                    op: AstBinaryOp::LogOr,
                    lhs: Box::new(self.lower_cond(l, depth + 1)),
                    rhs: Box::new(self.lower_cond(r, depth + 1)),
                },
                AstType::Bool,
                None,
            ),
        }
    }

    fn lower_var_key(&self, vk: VarKey) -> AstExpr {
        if let Some(&eid) = self.mirrored.var_to_expr.get(&vk) {
            self.lower_expr(eid, None, 0, &mut BTreeSet::new())
        } else {
            AstExpr::int_lit(0, 32, false, None)
        }
    }

    pub(crate) fn lower_value(
        &self,
        vid: ValueId,
        origin: Option<Address>,
        depth: usize,
        visiting: &mut BTreeSet<ValueId>,
    ) -> AstExpr {
        if depth < 128
            && let Some(info) = self.func.values.get(vid.index())
            && info.is_implied()
        {
            if let Some(&(def_expr, def_addr)) = self.assign_defs.get(&vid)
                && visiting.insert(vid)
            {
                let res = self.lower_expr(def_expr, def_addr.or(origin), depth + 1, visiting);
                visiting.remove(&vid);
                return res;
            }
            if let Some(&(laddr, lsize, def_addr)) = self.load_defs.get(&vid)
                && visiting.insert(vid)
            {
                let (dty, _) = self.value_ty(vid);
                let res = self.lower_load_rhs(laddr, lsize, &dty, def_addr.or(origin));
                visiting.remove(&vid);
                return res;
            }
            if let Some(&(slot, def_addr)) = self.load_slot_defs.get(&vid)
                && !self.callee_saved_slots.contains(&slot)
            {
                let (dty, _) = self.value_ty(vid);
                if let Some(res) = self.lower_load_slot_rhs(slot, &dty, def_addr.or(origin)) {
                    return res;
                }
            }
        }
        if let Some(info) = self.func.values.get(vid.index())
            && let ValueOrigin::LiveIn(vn) = info.origin
            && let Some(reg) = self.isa.info().registers.enclosing(vn)
            && matches!(reg.name.as_str(), "zero" | "xzr" | "wzr")
        {
            return AstExpr::int_lit(0, info.bits, false, origin);
        }
        if self.suppressed_values.contains(&vid) {
            if let Some(info) = self.func.values.get(vid.index())
                && let ValueOrigin::LiveIn(vn) = info.origin
                && Some(vn) == self.func.sp_reg
            {
                let arr_ty = AstType::Array {
                    elem: Box::new(AstType::uint(8)),
                    len: self.sp_frame_size,
                };
                return AstExpr::new(
                    AstExprKind::Binary {
                        op: AstBinaryOp::Add,
                        lhs: Box::new(AstExpr::new(
                            AstExprKind::Var("stack_frame".to_string()),
                            arr_ty,
                            origin,
                        )),
                        rhs: Box::new(AstExpr::int_lit(
                            u128::from(self.sp_frame_base),
                            info.bits.max(64),
                            false,
                            origin,
                        )),
                    },
                    AstType::uint(info.bits.max(64)),
                    origin,
                );
            }
            let bits = self
                .func
                .values
                .get(vid.index())
                .map_or(self.abi.ptr_bits, |i| i.bits);
            return AstExpr::int_lit(0, bits, false, origin);
        }
        let name = self
            .value_names
            .get(&vid)
            .cloned()
            .unwrap_or_else(|| format!("v_{}", vid.0));
        let (ty, tid) = self.value_ty(vid);
        AstExpr::var(name, ty, origin).with_type_id(tid)
    }

    pub(crate) fn lower_expr(
        &self,
        expr_id: ExprId,
        origin: Option<Address>,
        depth: usize,
        visiting: &mut BTreeSet<ValueId>,
    ) -> AstExpr {
        if depth > 192 {
            return AstExpr::int_lit(0, 64, false, origin);
        }
        let Some(expr) = self.func.exprs.get(expr_id.index()) else {
            return AstExpr::int_lit(0, 64, false, origin);
        };
        match expr {
            PureExpr::Const { bits, value } => AstExpr::int_lit(*value, *bits, false, origin),
            PureExpr::Value(v) => self.lower_value(*v, origin, depth, visiting),
            PureExpr::Unary { op, bits, arg } => {
                let inner = self.lower_expr(*arg, origin, depth + 1, visiting);
                let ty = if op.is_predicate() {
                    AstType::Bool
                } else if op.is_float() && *op != UnaryOp::FloatTrunc {
                    AstType::Float { bits: *bits }
                } else {
                    AstType::Int {
                        bits: *bits,
                        signed: matches!(op, UnaryOp::Neg | UnaryOp::FloatTrunc),
                    }
                };
                match op {
                    UnaryOp::Neg => {
                        let val = float_to_int_bits(inner, origin);
                        if *bits < 32 {
                            let neg = AstExpr::new(
                                AstExprKind::Unary {
                                    op: AstUnaryOp::Neg,
                                    arg: Box::new(val),
                                },
                                AstType::sint(32),
                                origin,
                            );
                            AstExpr::new(
                                AstExprKind::Cast {
                                    target: ty.clone(),
                                    expr: Box::new(neg),
                                },
                                ty,
                                origin,
                            )
                        } else {
                            AstExpr::new(
                                AstExprKind::Unary {
                                    op: AstUnaryOp::Neg,
                                    arg: Box::new(val),
                                },
                                ty,
                                origin,
                            )
                        }
                    }
                    UnaryOp::FloatNeg => AstExpr::new(
                        AstExprKind::Unary {
                            op: AstUnaryOp::Neg,
                            arg: Box::new(as_float_bits(inner, *bits, origin)),
                        },
                        ty,
                        origin,
                    ),
                    UnaryOp::BitNot => lower_bitnot_expr(inner, *bits, origin),
                    UnaryOp::BoolNot => AstExpr::new(
                        AstExprKind::Unary {
                            op: AstUnaryOp::LogNot,
                            arg: Box::new(inner),
                        },
                        AstType::Bool,
                        origin,
                    ),
                    UnaryOp::Bswap => {
                        let (fname, c_bits) = match *bits {
                            0..=16 => ("__builtin_bswap16", 16u16),
                            17..=32 => ("__builtin_bswap32", 32u16),
                            _ => ("__builtin_bswap64", 64u16),
                        };
                        let arg_ty = AstType::uint(c_bits);
                        let cast_arg = AstExpr::new(
                            AstExprKind::Cast {
                                target: arg_ty.clone(),
                                expr: Box::new(inner),
                            },
                            arg_ty,
                            origin,
                        );
                        make_builtin_call(fname, vec![cast_arg], ty, origin)
                    }
                    UnaryOp::PopCount => {
                        let (fname, c_bits) = if *bits <= 32 {
                            ("__builtin_popcount", 32u16)
                        } else {
                            ("__builtin_popcountll", 64u16)
                        };
                        let arg_ty = AstType::uint(c_bits);
                        let cast_arg = AstExpr::new(
                            AstExprKind::Cast {
                                target: arg_ty.clone(),
                                expr: Box::new(inner),
                            },
                            arg_ty,
                            origin,
                        );
                        make_builtin_call(fname, vec![cast_arg], ty, origin)
                    }
                    UnaryOp::LzCount => {
                        let (fname, c_bits) = if *bits <= 32 {
                            ("__builtin_clz", 32u16)
                        } else {
                            ("__builtin_clzll", 64u16)
                        };
                        let arg_ty = AstType::uint(c_bits);
                        let cast_arg = AstExpr::new(
                            AstExprKind::Cast {
                                target: arg_ty.clone(),
                                expr: Box::new(inner),
                            },
                            arg_ty.clone(),
                            origin,
                        );
                        let is_zero = AstExpr::new(
                            AstExprKind::Binary {
                                op: AstBinaryOp::Eq,
                                lhs: Box::new(cast_arg.clone()),
                                rhs: Box::new(AstExpr::int_lit(0, c_bits, false, origin)),
                            },
                            AstType::Bool,
                            origin,
                        );
                        let clz_call =
                            make_builtin_call(fname, vec![cast_arg], AstType::sint(32), origin);
                        AstExpr::new(
                            AstExprKind::Ternary {
                                cond: Box::new(is_zero),
                                then_expr: Box::new(AstExpr::int_lit(
                                    u128::from(c_bits),
                                    32,
                                    true,
                                    origin,
                                )),
                                else_expr: Box::new(clz_call),
                            },
                            ty,
                            origin,
                        )
                    }
                    UnaryOp::FloatTrunc => {
                        let sb = self.func.expr_bits(*arg).unwrap_or(*bits).max(32);
                        AstExpr::new(
                            AstExprKind::Cast {
                                target: ty.clone(),
                                expr: Box::new(as_float_bits(inner, sb, origin)),
                            },
                            ty,
                            origin,
                        )
                    }
                    UnaryOp::FloatNaN => {
                        let sb = self.func.expr_bits(*arg).unwrap_or(64).max(32);
                        let fv = as_float_bits(inner, sb, origin);
                        AstExpr::new(
                            AstExprKind::Binary {
                                op: AstBinaryOp::Ne,
                                lhs: Box::new(fv.clone()),
                                rhs: Box::new(fv),
                            },
                            AstType::Bool,
                            origin,
                        )
                    }
                    UnaryOp::FloatAbs
                    | UnaryOp::FloatSqrt
                    | UnaryOp::FloatCeil
                    | UnaryOp::FloatFloor
                    | UnaryOp::FloatRound => {
                        let fname = match op {
                            UnaryOp::FloatAbs => "__builtin_fabs",
                            UnaryOp::FloatSqrt => "__builtin_sqrt",
                            UnaryOp::FloatCeil => "__builtin_ceil",
                            UnaryOp::FloatFloor => "__builtin_floor",
                            _ => "__builtin_round",
                        };
                        let fv = as_float_bits(inner, *bits, origin);
                        make_builtin_call(fname, vec![fv], ty, origin)
                    }
                }
            }
            PureExpr::Binary { op, bits, lhs, rhs } => self.lower_binary(
                BinSpec {
                    op: *op,
                    bits: *bits,
                    lhs: *lhs,
                    rhs: *rhs,
                },
                origin,
                depth + 1,
                visiting,
            ),
            PureExpr::Select {
                bits,
                cond,
                then_val,
                else_val,
            } => AstExpr::new(
                AstExprKind::Ternary {
                    cond: Box::new(self.lower_expr(*cond, origin, depth + 1, visiting)),
                    then_expr: Box::new(self.lower_expr(*then_val, origin, depth + 1, visiting)),
                    else_expr: Box::new(self.lower_expr(*else_val, origin, depth + 1, visiting)),
                },
                AstType::uint(*bits),
                origin,
            ),
            PureExpr::Extract { low_bit, bits, src } => {
                if let Some(simplified) = self.simplify_slice_of_insert(
                    (*low_bit, *bits),
                    *src,
                    origin,
                    depth + 1,
                    visiting,
                ) {
                    return float_to_int_bits(simplified, origin);
                }
                let inner =
                    float_to_int_bits(self.lower_expr(*src, origin, depth + 1, visiting), origin);
                let shifted = if *low_bit == 0 {
                    inner
                } else {
                    let ty = inner.ty.clone();
                    AstExpr::new(
                        AstExprKind::Binary {
                            op: AstBinaryOp::Shr,
                            lhs: Box::new(inner),
                            rhs: Box::new(AstExpr::int_lit(
                                u128::from(*low_bit),
                                32,
                                false,
                                origin,
                            )),
                        },
                        ty,
                        origin,
                    )
                };
                AstExpr::new(
                    AstExprKind::Cast {
                        target: AstType::uint(*bits),
                        expr: Box::new(shifted),
                    },
                    AstType::uint(*bits),
                    origin,
                )
            }
            PureExpr::Insert {
                low_bit,
                bits,
                dst,
                src,
            } => {
                let s_width = self.func.expr_bits(*src).unwrap_or(0);
                let eff_bits = (*bits).clamp(8, 128);
                if *low_bit == 0 && s_width >= eff_bits {
                    return self.lower_expr(*src, origin, depth + 1, visiting);
                }
                if *low_bit >= eff_bits {
                    return self.lower_expr(*dst, origin, depth + 1, visiting);
                }
                let d =
                    float_to_int_bits(self.lower_expr(*dst, origin, depth + 1, visiting), origin);
                let mut s =
                    float_to_int_bits(self.lower_expr(*src, origin, depth + 1, visiting), origin);
                let s_promoted = s_width < 32
                    && matches!(
                        s.kind,
                        AstExprKind::Binary { .. } | AstExprKind::Unary { .. }
                    );
                if s_width > 0
                    && s_width < eff_bits
                    && (!matches!(s.ty, AstType::Int { signed: false, bits: b } if b == s_width)
                        || s_promoted)
                {
                    let ut = AstType::uint(s_width);
                    s = AstExpr::new(
                        AstExprKind::Cast {
                            target: ut.clone(),
                            expr: Box::new(s),
                        },
                        ut,
                        origin,
                    );
                }
                let res_ty = AstType::uint(eff_bits);
                let raw_mask = gndli_ir::bit_mask(s_width);
                let mask = raw_mask.checked_shl(u32::from(*low_bit)).unwrap_or(0);
                let keep_mask = (!mask) & gndli_ir::bit_mask(eff_bits);
                let wide_s = AstExpr::new(
                    AstExprKind::Cast {
                        target: res_ty.clone(),
                        expr: Box::new(s),
                    },
                    res_ty.clone(),
                    origin,
                );
                let shifted_s = if *low_bit == 0 {
                    wide_s
                } else {
                    AstExpr::new(
                        AstExprKind::Binary {
                            op: AstBinaryOp::Shl,
                            lhs: Box::new(wide_s),
                            rhs: Box::new(AstExpr::int_lit(
                                u128::from(*low_bit),
                                32,
                                false,
                                origin,
                            )),
                        },
                        res_ty.clone(),
                        origin,
                    )
                };
                if keep_mask == 0 {
                    return shifted_s;
                }
                let masked_d = AstExpr::new(
                    AstExprKind::Binary {
                        op: AstBinaryOp::BitAnd,
                        lhs: Box::new(AstExpr::new(
                            AstExprKind::Cast {
                                target: res_ty.clone(),
                                expr: Box::new(d),
                            },
                            res_ty.clone(),
                            origin,
                        )),
                        rhs: Box::new(AstExpr::int_lit(keep_mask, eff_bits, false, origin)),
                    },
                    res_ty.clone(),
                    origin,
                );
                AstExpr::new(
                    AstExprKind::Binary {
                        op: AstBinaryOp::BitOr,
                        lhs: Box::new(masked_d),
                        rhs: Box::new(shifted_s),
                    },
                    res_ty,
                    origin,
                )
            }
            PureExpr::Concat { bits, hi, lo } => {
                let h =
                    float_to_int_bits(self.lower_expr(*hi, origin, depth + 1, visiting), origin);
                let l =
                    float_to_int_bits(self.lower_expr(*lo, origin, depth + 1, visiting), origin);
                let lo_bits = self.func.expr_bits(*lo).unwrap_or(l.ty.bit_width()).min(63);
                let res_ty = AstType::uint((*bits).max(8));
                let wide_h = AstExpr::new(
                    AstExprKind::Cast {
                        target: res_ty.clone(),
                        expr: Box::new(h),
                    },
                    res_ty.clone(),
                    origin,
                );
                let shifted_h = AstExpr::new(
                    AstExprKind::Binary {
                        op: AstBinaryOp::Shl,
                        lhs: Box::new(wide_h),
                        rhs: Box::new(AstExpr::int_lit(u128::from(lo_bits), 32, false, origin)),
                    },
                    res_ty.clone(),
                    origin,
                );
                let wide_l = AstExpr::new(
                    AstExprKind::Cast {
                        target: res_ty.clone(),
                        expr: Box::new(l),
                    },
                    res_ty.clone(),
                    origin,
                );
                AstExpr::new(
                    AstExprKind::Binary {
                        op: AstBinaryOp::BitOr,
                        lhs: Box::new(shifted_h),
                        rhs: Box::new(wide_l),
                    },
                    res_ty,
                    origin,
                )
            }
            PureExpr::Cast { bits, kind, src } => {
                if *kind == CastKind::Trunc
                    && let Some(simplified) =
                        self.simplify_slice_of_insert((0, *bits), *src, origin, depth + 1, visiting)
                {
                    return simplified;
                }
                let inner = self.lower_expr(*src, origin, depth + 1, visiting);
                let src_bits = self.func.expr_bits(*src).unwrap_or(inner.ty.bit_width());
                lower_cast_expr(*kind, *bits, src_bits, inner, origin)
            }
            PureExpr::AddrOf { slot, .. } => {
                let name = self
                    .slot_names
                    .get(slot)
                    .cloned()
                    .unwrap_or_else(|| format!("slot_{}", slot.0));
                let sty = self
                    .local_decls
                    .get(&name)
                    .map_or_else(|| AstType::uint(8), |v| v.ty.clone());
                AstExpr::new(
                    AstExprKind::Unary {
                        op: AstUnaryOp::AddrOf,
                        arg: Box::new(AstExpr::var(name, sty.clone(), origin)),
                    },
                    AstType::ptr(sty),
                    origin,
                )
            }
            PureExpr::GlobalAddr { bits, addr } => {
                if let Some(s) = read_ro_c_string(self.view, *addr) {
                    return AstExpr::new(AstExprKind::StrLit(s), AstType::c_str(), origin);
                }
                if let Some(sym) = self.view.symbols_at(*addr).into_iter().find(|s| {
                    !s.name.is_empty() && !s.name.starts_with('.') && !is_mapping_symbol(s)
                }) {
                    let base_name = sym.name.split('@').next().unwrap_or(&sym.name);
                    let clean = sanitize_c_ident(base_name, &format!("g_{:x}", addr.offset));
                    return AstExpr::new(
                        AstExprKind::Unary {
                            op: AstUnaryOp::AddrOf,
                            arg: Box::new(AstExpr::new(
                                AstExprKind::Global {
                                    name: clean,
                                    addr: *addr,
                                },
                                AstType::uint(8),
                                origin,
                            )),
                        },
                        AstType::ptr(AstType::uint(8)),
                        origin,
                    );
                }
                AstExpr::int_lit(u128::from(addr.offset), *bits, false, origin)
            }
            PureExpr::PtrAdd {
                bits,
                base,
                index,
                stride,
            } => {
                let b = self.lower_expr(*base, origin, depth + 1, visiting);
                let idx = self.lower_expr(*index, origin, depth + 1, visiting);
                if *stride > 0
                    && matches!(&b.ty, AstType::Ptr { pointee, .. } | AstType::Array { elem: pointee, .. } if pointee.bit_width() == (*stride as u16).saturating_mul(8) && pointee.is_int_or_bool())
                {
                    let ety = match &b.ty {
                        AstType::Ptr { pointee, .. } | AstType::Array { elem: pointee, .. } => {
                            (**pointee).clone()
                        }
                        _ => AstType::uint((*stride as u16) * 8),
                    };
                    let elem = AstExpr::new(
                        AstExprKind::Index {
                            base: Box::new(b),
                            index: Box::new(idx),
                        },
                        ety.clone(),
                        origin,
                    );
                    return AstExpr::new(
                        AstExprKind::Unary {
                            op: AstUnaryOp::AddrOf,
                            arg: Box::new(elem),
                        },
                        AstType::ptr(ety),
                        origin,
                    );
                }
                let scaled = if *stride == 1 {
                    idx
                } else {
                    AstExpr::new(
                        AstExprKind::Binary {
                            op: AstBinaryOp::Mul,
                            lhs: Box::new(idx),
                            rhs: Box::new(AstExpr::int_lit(
                                *stride as u64 as u128,
                                *bits,
                                true,
                                origin,
                            )),
                        },
                        AstType::sint(*bits),
                        origin,
                    )
                };
                AstExpr::new(
                    AstExprKind::Binary {
                        op: AstBinaryOp::Add,
                        lhs: Box::new(b),
                        rhs: Box::new(scaled),
                    },
                    AstType::uint(*bits),
                    origin,
                )
            }
            PureExpr::PtrSub { bits, base, offset } => {
                let b = self.lower_expr(*base, origin, depth + 1, visiting);
                if *offset == 0 {
                    return b;
                }
                let (op, mag) = if *offset < 0 {
                    (AstBinaryOp::Sub, offset.unsigned_abs())
                } else {
                    (AstBinaryOp::Add, *offset as u64)
                };
                AstExpr::new(
                    AstExprKind::Binary {
                        op,
                        lhs: Box::new(b),
                        rhs: Box::new(AstExpr::int_lit(u128::from(mag), *bits, false, origin)),
                    },
                    AstType::uint(*bits),
                    origin,
                )
            }
            PureExpr::FieldAccess {
                base,
                struct_ty,
                field_offset,
                field_name,
                ..
            } => {
                let b = self.lower_expr(*base, origin, depth + 1, visiting);
                let store = self.view.types();
                let cur = crate::lower_fields::ensure_struct_ptr_base(b, store, *struct_ty, origin);
                let member = if let Some((fname, fty)) =
                    crate::lower_fields::resolve_direct_struct_field(
                        store,
                        *struct_ty,
                        *field_offset,
                        field_name,
                    ) {
                    AstExpr::new(
                        AstExprKind::Member {
                            base: Box::new(cur),
                            field: fname,
                            is_arrow: true,
                        },
                        fty,
                        origin,
                    )
                } else {
                    AstExpr::new(
                        AstExprKind::Member {
                            base: Box::new(cur),
                            field: field_name.clone(),
                            is_arrow: true,
                        },
                        AstType::Void,
                        origin,
                    )
                };
                let ptr_ty = AstType::ptr(member.ty.clone());
                AstExpr::new(
                    AstExprKind::Unary {
                        op: AstUnaryOp::AddrOf,
                        arg: Box::new(member),
                    },
                    ptr_ty,
                    origin,
                )
            }
            PureExpr::Unknown { bits, reason } => AstExpr::new(
                AstExprKind::Raw(format!("0 /* {} */", reason.replace("*/", "* /"))),
                AstType::uint(*bits),
                origin,
            ),
        }
    }
}

pub(crate) use crate::lower_expr_bin::make_builtin_call;

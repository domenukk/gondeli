// SPDX-License-Identifier: MIT OR Apache-2.0
//! Binary-operation and builtin-call lowering helpers for [`crate::lower_expr`].

use std::collections::BTreeSet;

use gndli_core::Address;
use gndli_ir::{BinaryOp, ValueId};

use crate::ast::{AstBinaryOp, AstExpr, AstExprKind, AstType};
use crate::lower_ast::LowerCtx;
use crate::lower_expr::BinSpec;
use crate::lower_float::{as_float_bits, float_to_int_bits};

impl LowerCtx<'_> {
    pub(crate) fn lower_binary(
        &self,
        spec: BinSpec,
        origin: Option<Address>,
        depth: usize,
        visiting: &mut BTreeSet<ValueId>,
    ) -> AstExpr {
        let BinSpec { op, bits, lhs, rhs } = spec;
        let mut l = self.lower_expr(lhs, origin, depth, visiting);
        let mut r = self.lower_expr(rhs, origin, depth, visiting);
        if op.is_float() {
            let op_bits = self.func.expr_bits(lhs).unwrap_or(bits).max(32);
            l = as_float_bits(l, op_bits, origin);
            r = as_float_bits(r, op_bits, origin);
        } else {
            l = float_to_int_bits(l, origin);
            r = float_to_int_bits(r, origin);
        }
        let signed_op = matches!(
            op,
            BinaryOp::SDiv
                | BinaryOp::SRem
                | BinaryOp::AShr
                | BinaryOp::SLt
                | BinaryOp::SLe
                | BinaryOp::SGt
                | BinaryOp::SGe
                | BinaryOp::SMin
                | BinaryOp::SMax
        );
        if signed_op {
            let op_bits = self.func.expr_bits(lhs).unwrap_or(bits).max(8);
            let st = AstType::sint(op_bits);
            if !matches!(l.ty, AstType::Int { signed: true, .. }) {
                l = AstExpr::new(
                    AstExprKind::Cast {
                        target: st.clone(),
                        expr: Box::new(l),
                    },
                    st.clone(),
                    origin,
                );
            }
            if !matches!(r.ty, AstType::Int { signed: true, .. }) {
                r = AstExpr::new(
                    AstExprKind::Cast {
                        target: st.clone(),
                        expr: Box::new(r),
                    },
                    st,
                    origin,
                );
            }
        } else if op == BinaryOp::LShr && matches!(l.ty, AstType::Int { signed: true, .. }) {
            let op_bits = self.func.expr_bits(lhs).unwrap_or(bits).max(8);
            let ut = AstType::uint(op_bits);
            l = AstExpr::new(
                AstExprKind::Cast {
                    target: ut.clone(),
                    expr: Box::new(l),
                },
                ut,
                origin,
            );
        }
        let res_ty = if op.is_predicate() {
            AstType::Bool
        } else if op.is_float() {
            AstType::Float { bits }
        } else if signed_op {
            AstType::sint(bits)
        } else {
            AstType::uint(bits)
        };

        let simple = match op {
            BinaryOp::Add | BinaryOp::FAdd => Some(AstBinaryOp::Add),
            BinaryOp::Sub | BinaryOp::FSub => Some(AstBinaryOp::Sub),
            BinaryOp::Mul | BinaryOp::FMul => Some(AstBinaryOp::Mul),
            BinaryOp::UDiv | BinaryOp::SDiv | BinaryOp::FDiv => Some(AstBinaryOp::Div),
            BinaryOp::URem | BinaryOp::SRem => Some(AstBinaryOp::Rem),
            BinaryOp::BitAnd => Some(AstBinaryOp::BitAnd),
            BinaryOp::BitOr => Some(AstBinaryOp::BitOr),
            BinaryOp::BitXor | BinaryOp::BoolXor => Some(AstBinaryOp::BitXor),
            BinaryOp::Shl => Some(AstBinaryOp::Shl),
            BinaryOp::LShr | BinaryOp::AShr => Some(AstBinaryOp::Shr),
            BinaryOp::Eq | BinaryOp::FEq => Some(AstBinaryOp::Eq),
            BinaryOp::Ne | BinaryOp::FNe => Some(AstBinaryOp::Ne),
            BinaryOp::ULt | BinaryOp::SLt | BinaryOp::FLt => Some(AstBinaryOp::Lt),
            BinaryOp::ULe | BinaryOp::SLe | BinaryOp::FLe => Some(AstBinaryOp::Le),
            BinaryOp::UGt | BinaryOp::SGt => Some(AstBinaryOp::Gt),
            BinaryOp::UGe | BinaryOp::SGe => Some(AstBinaryOp::Ge),
            BinaryOp::BoolAnd => Some(AstBinaryOp::LogAnd),
            BinaryOp::BoolOr => Some(AstBinaryOp::LogOr),
            _ => None,
        };
        if let Some(bop) = simple {
            return AstExpr::new(
                AstExprKind::Binary {
                    op: bop,
                    lhs: Box::new(l),
                    rhs: Box::new(r),
                },
                res_ty,
                origin,
            );
        }

        match op {
            BinaryOp::Rol | BinaryOp::Ror => {
                let w = match bits {
                    0..=8 => 8u16,
                    9..=16 => 16u16,
                    17..=32 => 32u16,
                    33..=64 => 64u16,
                    _ => 128u16,
                };
                let mask_val = u128::from(w - 1);
                let ut = AstType::uint(w);
                let ul = AstExpr::new(
                    AstExprKind::Cast {
                        target: ut.clone(),
                        expr: Box::new(l),
                    },
                    ut.clone(),
                    origin,
                );
                let ur = AstExpr::new(
                    AstExprKind::Cast {
                        target: AstType::uint(32),
                        expr: Box::new(r),
                    },
                    AstType::uint(32),
                    origin,
                );
                let amt = AstExpr::new(
                    AstExprKind::Binary {
                        op: AstBinaryOp::BitAnd,
                        lhs: Box::new(ur),
                        rhs: Box::new(AstExpr::int_lit(mask_val, 32, false, origin)),
                    },
                    AstType::uint(32),
                    origin,
                );
                let rev = AstExpr::new(
                    AstExprKind::Binary {
                        op: AstBinaryOp::BitAnd,
                        lhs: Box::new(AstExpr::new(
                            AstExprKind::Binary {
                                op: AstBinaryOp::Sub,
                                lhs: Box::new(AstExpr::int_lit(u128::from(w), 32, false, origin)),
                                rhs: Box::new(amt.clone()),
                            },
                            AstType::uint(32),
                            origin,
                        )),
                        rhs: Box::new(AstExpr::int_lit(mask_val, 32, false, origin)),
                    },
                    AstType::uint(32),
                    origin,
                );
                let (op1, op2) = if op == BinaryOp::Rol {
                    (AstBinaryOp::Shl, AstBinaryOp::Shr)
                } else {
                    (AstBinaryOp::Shr, AstBinaryOp::Shl)
                };
                AstExpr::new(
                    AstExprKind::Binary {
                        op: AstBinaryOp::BitOr,
                        lhs: Box::new(AstExpr::new(
                            AstExprKind::Binary {
                                op: op1,
                                lhs: Box::new(ul.clone()),
                                rhs: Box::new(amt),
                            },
                            ut.clone(),
                            origin,
                        )),
                        rhs: Box::new(AstExpr::new(
                            AstExprKind::Binary {
                                op: op2,
                                lhs: Box::new(ul),
                                rhs: Box::new(rev),
                            },
                            ut,
                            origin,
                        )),
                    },
                    res_ty,
                    origin,
                )
            }
            BinaryOp::UMin | BinaryOp::SMin | BinaryOp::UMax | BinaryOp::SMax => {
                let cmp = if matches!(op, BinaryOp::UMin | BinaryOp::SMin) {
                    AstBinaryOp::Lt
                } else {
                    AstBinaryOp::Gt
                };
                AstExpr::new(
                    AstExprKind::Ternary {
                        cond: Box::new(AstExpr::new(
                            AstExprKind::Binary {
                                op: cmp,
                                lhs: Box::new(l.clone()),
                                rhs: Box::new(r.clone()),
                            },
                            AstType::Bool,
                            origin,
                        )),
                        then_expr: Box::new(l),
                        else_expr: Box::new(r),
                    },
                    res_ty,
                    origin,
                )
            }
            BinaryOp::Carry | BinaryOp::SCarry | BinaryOp::SBorrow => {
                let op_bits = self.func.expr_bits(lhs).unwrap_or(bits).clamp(8, 64);
                let ut = AstType::uint(op_bits);
                let st = AstType::sint(op_bits);
                match op {
                    BinaryOp::Carry => {
                        let ul = AstExpr::new(
                            AstExprKind::Cast {
                                target: ut.clone(),
                                expr: Box::new(l),
                            },
                            ut.clone(),
                            origin,
                        );
                        let ur = AstExpr::new(
                            AstExprKind::Cast {
                                target: ut.clone(),
                                expr: Box::new(r),
                            },
                            ut.clone(),
                            origin,
                        );
                        let sum = AstExpr::new(
                            AstExprKind::Binary {
                                op: AstBinaryOp::Add,
                                lhs: Box::new(ul.clone()),
                                rhs: Box::new(ur),
                            },
                            ut,
                            origin,
                        );
                        AstExpr::new(
                            AstExprKind::Binary {
                                op: AstBinaryOp::Lt,
                                lhs: Box::new(sum),
                                rhs: Box::new(ul),
                            },
                            AstType::Bool,
                            origin,
                        )
                    }
                    BinaryOp::SCarry | BinaryOp::SBorrow => {
                        let sl = AstExpr::new(
                            AstExprKind::Cast {
                                target: st.clone(),
                                expr: Box::new(l),
                            },
                            st.clone(),
                            origin,
                        );
                        let sr = AstExpr::new(
                            AstExprKind::Cast {
                                target: st.clone(),
                                expr: Box::new(r),
                            },
                            st.clone(),
                            origin,
                        );
                        let zero = AstExpr::int_lit(0, op_bits, true, origin);
                        let (arith, cmp1) = if op == BinaryOp::SCarry {
                            (AstBinaryOp::Add, AstBinaryOp::Ge)
                        } else {
                            (AstBinaryOp::Sub, AstBinaryOp::Lt)
                        };
                        let xor_lr = AstExpr::new(
                            AstExprKind::Binary {
                                op: AstBinaryOp::BitXor,
                                lhs: Box::new(sl.clone()),
                                rhs: Box::new(sr.clone()),
                            },
                            st.clone(),
                            origin,
                        );
                        let res = AstExpr::new(
                            AstExprKind::Binary {
                                op: arith,
                                lhs: Box::new(sl.clone()),
                                rhs: Box::new(sr),
                            },
                            st.clone(),
                            origin,
                        );
                        let xor_rl = AstExpr::new(
                            AstExprKind::Binary {
                                op: AstBinaryOp::BitXor,
                                lhs: Box::new(res),
                                rhs: Box::new(sl),
                            },
                            st,
                            origin,
                        );
                        AstExpr::new(
                            AstExprKind::Binary {
                                op: AstBinaryOp::LogAnd,
                                lhs: Box::new(AstExpr::new(
                                    AstExprKind::Binary {
                                        op: cmp1,
                                        lhs: Box::new(xor_lr),
                                        rhs: Box::new(zero.clone()),
                                    },
                                    AstType::Bool,
                                    origin,
                                )),
                                rhs: Box::new(AstExpr::new(
                                    AstExprKind::Binary {
                                        op: AstBinaryOp::Lt,
                                        lhs: Box::new(xor_rl),
                                        rhs: Box::new(zero),
                                    },
                                    AstType::Bool,
                                    origin,
                                )),
                            },
                            AstType::Bool,
                            origin,
                        )
                    }
                    _ => AstExpr::bool_lit(false, origin),
                }
            }
            _ => AstExpr::int_lit(0, bits, false, origin),
        }
    }
}

pub(crate) fn make_builtin_call(
    name: &str,
    args: Vec<AstExpr>,
    ret_ty: AstType,
    origin: Option<Address>,
) -> AstExpr {
    AstExpr::new(
        AstExprKind::Call {
            callee: Box::new(AstExpr::new(
                AstExprKind::Global {
                    name: name.to_string(),
                    addr: origin.unwrap_or_default(),
                },
                AstType::Void,
                origin,
            )),
            args,
            target_addr: None,
        },
        ret_ty,
        origin,
    )
}

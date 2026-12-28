//! Pure `PcodeOp` lowering methods on [`crate::lower::LowerCtx`].

use gndli_core::Address;
use gndli_sleigh::{PcodeInst, PcodeOp};

use crate::ir::{BinaryOp, CastKind, ExprId, PureExpr, UnaryOp};
use crate::lower::LowerCtx;
use crate::lower_util::vn_bits;

impl LowerCtx<'_> {
    pub(crate) fn lower_pure_op(
        &mut self,
        seq: usize,
        op: &PcodeInst,
        origin: Option<Address>,
        effects: &mut Vec<crate::ir::EffectId>,
    ) {
        let Some(out) = op.output else {
            return;
        };
        let out_bits = vn_bits(out);

        let expr = match op.op {
            PcodeOp::IntZExt => {
                let Some(&a) = op.inputs.first() else { return };
                let src = self.read_varnode(seq, a, origin, effects);
                self.coerce_zext_or_trunc(src, out_bits)
            }
            PcodeOp::IntSExt => {
                let Some(&a) = op.inputs.first() else { return };
                let src = self.read_varnode(seq, a, origin, effects);
                self.coerce_sext_or_trunc(src, out_bits)
            }
            PcodeOp::FloatInt2Float => {
                let Some(&a) = op.inputs.first() else { return };
                let src = self.read_varnode(seq, a, origin, effects);
                self.func.alloc_expr(PureExpr::Cast {
                    bits: out_bits,
                    kind: CastKind::IntToFloat,
                    src,
                })
            }
            PcodeOp::FloatFloat2Float => {
                let Some(&a) = op.inputs.first() else { return };
                let src = self.read_varnode(seq, a, origin, effects);
                self.func.alloc_expr(PureExpr::Cast {
                    bits: out_bits,
                    kind: CastKind::FloatToFloat,
                    src,
                })
            }
            PcodeOp::FloatTrunc => {
                let Some(&a) = op.inputs.first() else { return };
                let src = self.read_varnode(seq, a, origin, effects);
                self.func.alloc_expr(PureExpr::Cast {
                    bits: out_bits,
                    kind: CastKind::FloatToInt,
                    src,
                })
            }
            PcodeOp::Int2Comp => self.unary_same(seq, op, UnaryOp::Neg, out_bits, origin, effects),
            PcodeOp::IntNegate => {
                self.unary_same(seq, op, UnaryOp::BitNot, out_bits, origin, effects)
            }
            PcodeOp::BoolNegate => {
                let Some(&a) = op.inputs.first() else { return };
                let raw = self.read_varnode(seq, a, origin, effects);
                let b = self.make_bool(raw);
                let neg = self.func.alloc_expr(PureExpr::Unary {
                    op: UnaryOp::BoolNot,
                    bits: 1,
                    arg: b,
                });
                self.coerce_zext_or_trunc(neg, out_bits)
            }
            PcodeOp::PopCount => {
                self.unary_raw(seq, op, UnaryOp::PopCount, out_bits, origin, effects)
            }
            PcodeOp::LzCount => {
                self.unary_raw(seq, op, UnaryOp::LzCount, out_bits, origin, effects)
            }
            PcodeOp::FloatNeg => {
                self.unary_same(seq, op, UnaryOp::FloatNeg, out_bits, origin, effects)
            }
            PcodeOp::FloatAbs => {
                self.unary_same(seq, op, UnaryOp::FloatAbs, out_bits, origin, effects)
            }
            PcodeOp::FloatSqrt => {
                self.unary_same(seq, op, UnaryOp::FloatSqrt, out_bits, origin, effects)
            }
            PcodeOp::FloatCeil => {
                self.unary_same(seq, op, UnaryOp::FloatCeil, out_bits, origin, effects)
            }
            PcodeOp::FloatFloor => {
                self.unary_same(seq, op, UnaryOp::FloatFloor, out_bits, origin, effects)
            }
            PcodeOp::FloatRound => {
                self.unary_same(seq, op, UnaryOp::FloatRound, out_bits, origin, effects)
            }
            PcodeOp::FloatNaN => {
                let Some(&a) = op.inputs.first() else { return };
                let arg = self.read_varnode(seq, a, origin, effects);
                let pred = self.func.alloc_expr(PureExpr::Unary {
                    op: UnaryOp::FloatNaN,
                    bits: 1,
                    arg,
                });
                self.coerce_zext_or_trunc(pred, out_bits)
            }
            PcodeOp::IntAdd => self.binary_arith(seq, op, BinaryOp::Add, out_bits, origin, effects),
            PcodeOp::IntSub => self.binary_arith(seq, op, BinaryOp::Sub, out_bits, origin, effects),
            PcodeOp::IntMult => {
                self.binary_arith(seq, op, BinaryOp::Mul, out_bits, origin, effects)
            }
            PcodeOp::IntDiv => {
                self.binary_arith(seq, op, BinaryOp::UDiv, out_bits, origin, effects)
            }
            PcodeOp::IntSDiv => {
                self.binary_arith(seq, op, BinaryOp::SDiv, out_bits, origin, effects)
            }
            PcodeOp::IntRem => {
                self.binary_arith(seq, op, BinaryOp::URem, out_bits, origin, effects)
            }
            PcodeOp::IntSRem => {
                self.binary_arith(seq, op, BinaryOp::SRem, out_bits, origin, effects)
            }
            PcodeOp::IntAnd => {
                self.binary_arith(seq, op, BinaryOp::BitAnd, out_bits, origin, effects)
            }
            PcodeOp::IntOr => {
                self.binary_arith(seq, op, BinaryOp::BitOr, out_bits, origin, effects)
            }
            PcodeOp::IntXor => {
                self.binary_arith(seq, op, BinaryOp::BitXor, out_bits, origin, effects)
            }
            PcodeOp::IntLeft => {
                self.binary_shift(seq, op, BinaryOp::Shl, out_bits, origin, effects)
            }
            PcodeOp::IntRight => {
                self.binary_shift(seq, op, BinaryOp::LShr, out_bits, origin, effects)
            }
            PcodeOp::IntSRight => {
                self.binary_shift(seq, op, BinaryOp::AShr, out_bits, origin, effects)
            }
            PcodeOp::IntCarry => {
                self.binary_pred(seq, op, BinaryOp::Carry, out_bits, origin, effects)
            }
            PcodeOp::IntSCarry => {
                self.binary_pred(seq, op, BinaryOp::SCarry, out_bits, origin, effects)
            }
            PcodeOp::IntSBorrow => {
                self.binary_pred(seq, op, BinaryOp::SBorrow, out_bits, origin, effects)
            }
            PcodeOp::IntEqual => self.binary_pred(seq, op, BinaryOp::Eq, out_bits, origin, effects),
            PcodeOp::IntNotEqual => {
                self.binary_pred(seq, op, BinaryOp::Ne, out_bits, origin, effects)
            }
            PcodeOp::IntLess => self.binary_pred(seq, op, BinaryOp::ULt, out_bits, origin, effects),
            PcodeOp::IntLessEqual => {
                self.binary_pred(seq, op, BinaryOp::ULe, out_bits, origin, effects)
            }
            PcodeOp::IntSLess => {
                self.binary_pred(seq, op, BinaryOp::SLt, out_bits, origin, effects)
            }
            PcodeOp::IntSLessEqual => {
                self.binary_pred(seq, op, BinaryOp::SLe, out_bits, origin, effects)
            }
            PcodeOp::BoolAnd => {
                self.binary_bool(seq, op, BinaryOp::BoolAnd, out_bits, origin, effects)
            }
            PcodeOp::BoolOr => {
                self.binary_bool(seq, op, BinaryOp::BoolOr, out_bits, origin, effects)
            }
            PcodeOp::BoolXor => {
                self.binary_bool(seq, op, BinaryOp::BoolXor, out_bits, origin, effects)
            }
            PcodeOp::FloatAdd => {
                self.binary_arith(seq, op, BinaryOp::FAdd, out_bits, origin, effects)
            }
            PcodeOp::FloatSub => {
                self.binary_arith(seq, op, BinaryOp::FSub, out_bits, origin, effects)
            }
            PcodeOp::FloatMult => {
                self.binary_arith(seq, op, BinaryOp::FMul, out_bits, origin, effects)
            }
            PcodeOp::FloatDiv => {
                self.binary_arith(seq, op, BinaryOp::FDiv, out_bits, origin, effects)
            }
            PcodeOp::FloatEqual => {
                self.binary_pred(seq, op, BinaryOp::FEq, out_bits, origin, effects)
            }
            PcodeOp::FloatNotEqual => {
                self.binary_pred(seq, op, BinaryOp::FNe, out_bits, origin, effects)
            }
            PcodeOp::FloatLess => {
                self.binary_pred(seq, op, BinaryOp::FLt, out_bits, origin, effects)
            }
            PcodeOp::FloatLessEqual => {
                self.binary_pred(seq, op, BinaryOp::FLe, out_bits, origin, effects)
            }
            PcodeOp::Piece => {
                let (Some(&hi_vn), Some(&lo_vn)) = (op.inputs.first(), op.inputs.get(1)) else {
                    return;
                };
                let hi = self.read_varnode(seq, hi_vn, origin, effects);
                let lo = self.read_varnode(seq, lo_vn, origin, effects);
                let hb = self.func.expr_bits(hi).unwrap_or(8);
                let lb = self.func.expr_bits(lo).unwrap_or(8);
                let Some(total) = hb.checked_add(lb) else {
                    return;
                };
                let cat = self.func.alloc_expr(PureExpr::Concat {
                    bits: total,
                    hi,
                    lo,
                });
                self.coerce_zext_or_trunc(cat, out_bits)
            }
            PcodeOp::SubPiece => {
                let (Some(&src_vn), Some(&off_vn)) = (op.inputs.first(), op.inputs.get(1)) else {
                    return;
                };
                let src = self.read_varnode(seq, src_vn, origin, effects);
                let src_bits = self.func.expr_bits(src).unwrap_or(out_bits);
                let low_bit_u64 = off_vn.offset.saturating_mul(8);
                if low_bit_u64 >= u64::from(src_bits) || low_bit_u64 > u64::from(u16::MAX) {
                    self.func.const_expr(out_bits, 0)
                } else {
                    let low_bit = low_bit_u64 as u16;
                    let avail = src_bits - low_bit;
                    if out_bits <= avail {
                        self.func.alloc_expr(PureExpr::Extract {
                            low_bit,
                            bits: out_bits,
                            src,
                        })
                    } else {
                        let part = self.func.alloc_expr(PureExpr::Extract {
                            low_bit,
                            bits: avail,
                            src,
                        });
                        self.coerce_zext_or_trunc(part, out_bits)
                    }
                }
            }
            PcodeOp::ZPull | PcodeOp::SPull => {
                let signed = op.op == PcodeOp::SPull;
                let (Some(&src_vn), Some(&off_vn)) = (op.inputs.first(), op.inputs.get(1)) else {
                    return;
                };
                let src = self.read_varnode(seq, src_vn, origin, effects);
                let src_bits = self.func.expr_bits(src).unwrap_or(out_bits);
                let width = op
                    .inputs
                    .get(2)
                    .map_or(out_bits, |w| (w.offset as u16).max(1));
                if off_vn.space == self.info.const_space
                    && off_vn.offset < u64::from(src_bits)
                    && let Ok(low_bit) = u16::try_from(off_vn.offset)
                {
                    let take = width.min(src_bits - low_bit).max(1);
                    let ext = self.func.alloc_expr(PureExpr::Extract {
                        low_bit,
                        bits: take,
                        src,
                    });
                    if signed {
                        self.coerce_sext_or_trunc(ext, out_bits)
                    } else {
                        self.coerce_zext_or_trunc(ext, out_bits)
                    }
                } else {
                    let off = self.read_varnode(seq, off_vn, origin, effects);
                    let off_c = self.coerce_zext_or_trunc(off, src_bits);
                    let shifted = self.func.alloc_expr(PureExpr::Binary {
                        op: if signed {
                            BinaryOp::AShr
                        } else {
                            BinaryOp::LShr
                        },
                        bits: src_bits,
                        lhs: src,
                        rhs: off_c,
                    });
                    if signed {
                        self.coerce_sext_or_trunc(shifted, out_bits)
                    } else {
                        self.coerce_zext_or_trunc(shifted, out_bits)
                    }
                }
            }
            PcodeOp::Insert => {
                let (Some(&dst_vn), Some(&src_vn), Some(&off_vn)) =
                    (op.inputs.first(), op.inputs.get(1), op.inputs.get(2))
                else {
                    return;
                };
                let dst = self.read_varnode(seq, dst_vn, origin, effects);
                let src = self.read_varnode(seq, src_vn, origin, effects);
                let dst_c = self.coerce_zext_or_trunc(dst, out_bits);
                let src_bits = self.func.expr_bits(src).unwrap_or(1);
                if off_vn.space == self.info.const_space
                    && let Ok(low_bit) = u16::try_from(off_vn.offset)
                    && u32::from(low_bit) < u32::from(out_bits)
                {
                    let max_take = out_bits - low_bit;
                    let src_c = self.coerce_zext_or_trunc(src, src_bits.min(max_take));
                    self.func.alloc_expr(PureExpr::Insert {
                        low_bit,
                        bits: out_bits,
                        dst: dst_c,
                        src: src_c,
                    })
                } else {
                    dst_c
                }
            }
            _ => return,
        };
        self.write_varnode(seq, out, expr, origin, effects);
    }

    fn unary_same(
        &mut self,
        seq: usize,
        op: &PcodeInst,
        uop: UnaryOp,
        out_bits: u16,
        origin: Option<Address>,
        effects: &mut Vec<crate::ir::EffectId>,
    ) -> ExprId {
        let Some(&a) = op.inputs.first() else {
            return self.func.const_expr(out_bits, 0);
        };
        let raw = self.read_varnode(seq, a, origin, effects);
        let arg = self.coerce_zext_or_trunc(raw, out_bits);
        self.func.alloc_expr(PureExpr::Unary {
            op: uop,
            bits: out_bits,
            arg,
        })
    }

    fn unary_raw(
        &mut self,
        seq: usize,
        op: &PcodeInst,
        uop: UnaryOp,
        out_bits: u16,
        origin: Option<Address>,
        effects: &mut Vec<crate::ir::EffectId>,
    ) -> ExprId {
        let Some(&a) = op.inputs.first() else {
            return self.func.const_expr(out_bits, 0);
        };
        let arg = self.read_varnode(seq, a, origin, effects);
        self.func.alloc_expr(PureExpr::Unary {
            op: uop,
            bits: out_bits,
            arg,
        })
    }

    fn binary_arith(
        &mut self,
        seq: usize,
        op: &PcodeInst,
        bop: BinaryOp,
        out_bits: u16,
        origin: Option<Address>,
        effects: &mut Vec<crate::ir::EffectId>,
    ) -> ExprId {
        let (Some(&a), Some(&b)) = (op.inputs.first(), op.inputs.get(1)) else {
            return self.func.const_expr(out_bits, 0);
        };
        let lhs_r = self.read_varnode(seq, a, origin, effects);
        let rhs_r = self.read_varnode(seq, b, origin, effects);
        let lhs = self.coerce_zext_or_trunc(lhs_r, out_bits);
        let rhs = self.coerce_zext_or_trunc(rhs_r, out_bits);
        self.func.alloc_expr(PureExpr::Binary {
            op: bop,
            bits: out_bits,
            lhs,
            rhs,
        })
    }

    fn binary_shift(
        &mut self,
        seq: usize,
        op: &PcodeInst,
        bop: BinaryOp,
        out_bits: u16,
        origin: Option<Address>,
        effects: &mut Vec<crate::ir::EffectId>,
    ) -> ExprId {
        let (Some(&a), Some(&b)) = (op.inputs.first(), op.inputs.get(1)) else {
            return self.func.const_expr(out_bits, 0);
        };
        let lhs_r = self.read_varnode(seq, a, origin, effects);
        let rhs_r = self.read_varnode(seq, b, origin, effects);
        let lhs = self.coerce_zext_or_trunc(lhs_r, out_bits);
        let rhs = self.coerce_zext_or_trunc(rhs_r, out_bits);
        self.func.alloc_expr(PureExpr::Binary {
            op: bop,
            bits: out_bits,
            lhs,
            rhs,
        })
    }

    fn binary_pred(
        &mut self,
        seq: usize,
        op: &PcodeInst,
        bop: BinaryOp,
        out_bits: u16,
        origin: Option<Address>,
        effects: &mut Vec<crate::ir::EffectId>,
    ) -> ExprId {
        let (Some(&a), Some(&b)) = (op.inputs.first(), op.inputs.get(1)) else {
            return self.func.const_expr(out_bits, 0);
        };
        let lhs_r = self.read_varnode(seq, a, origin, effects);
        let rhs_r = self.read_varnode(seq, b, origin, effects);
        let w = self
            .func
            .expr_bits(lhs_r)
            .unwrap_or(8)
            .max(self.func.expr_bits(rhs_r).unwrap_or(8));
        let lhs = self.coerce_zext_or_trunc(lhs_r, w);
        let rhs = self.coerce_zext_or_trunc(rhs_r, w);
        let pred = self.func.alloc_expr(PureExpr::Binary {
            op: bop,
            bits: 1,
            lhs,
            rhs,
        });
        self.coerce_zext_or_trunc(pred, out_bits)
    }

    fn binary_bool(
        &mut self,
        seq: usize,
        op: &PcodeInst,
        bop: BinaryOp,
        out_bits: u16,
        origin: Option<Address>,
        effects: &mut Vec<crate::ir::EffectId>,
    ) -> ExprId {
        let (Some(&a), Some(&b)) = (op.inputs.first(), op.inputs.get(1)) else {
            return self.func.const_expr(out_bits, 0);
        };
        let lhs_r = self.read_varnode(seq, a, origin, effects);
        let rhs_r = self.read_varnode(seq, b, origin, effects);
        let lhs = self.make_bool(lhs_r);
        let rhs = self.make_bool(rhs_r);
        let pred = self.func.alloc_expr(PureExpr::Binary {
            op: bop,
            bits: 1,
            lhs,
            rhs,
        });
        self.coerce_zext_or_trunc(pred, out_bits)
    }
}

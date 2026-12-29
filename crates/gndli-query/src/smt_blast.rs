// SPDX-License-Identifier: MIT OR Apache-2.0
//! Bit-vector bit-blaster lowering [`SymArena`] constraints into [`crate::smt_sat::CdclSolver`].

use std::collections::BTreeMap;

use gndli_ir::bit_mask;

use crate::smt::{SymArena, SymBinaryOp, SymExpr, SymExprId, SymUnaryOp};
use crate::smt_sat::{
    BitBlastOutcome, BlastDomainHint, BlastErr, BvAddResult, BvDivResult, CdclSolver, Lit,
    MAX_BV_BITS, SatBudget, SatOutcome,
};

struct BitBlaster<'a> {
    arena: &'a SymArena,
    sat: CdclSolver,
    cache: BTreeMap<SymExprId, Vec<Lit>>,
    var_bits: BTreeMap<String, Vec<Lit>>,
    hints: &'a BTreeMap<String, BlastDomainHint>,
}

#[derive(Clone, Copy)]
struct BlastFrame {
    id: SymExprId,
    ready: bool,
}

impl<'a> BitBlaster<'a> {
    fn new(
        arena: &'a SymArena,
        hints: &'a BTreeMap<String, BlastDomainHint>,
        budget: SatBudget,
    ) -> Self {
        Self {
            arena,
            sat: CdclSolver::new(budget),
            cache: BTreeMap::new(),
            var_bits: BTreeMap::new(),
            hints,
        }
    }

    fn const_bits(bits: u16, val: u128) -> Vec<Lit> {
        let w = bits.clamp(1, MAX_BV_BITS) as usize;
        let mut out = Vec::with_capacity(w);
        for i in 0..w {
            out.push(Lit::from_bool(((val >> i) & 1) != 0));
        }
        out
    }

    fn alloc_var(&mut self, name: &str, bits: u16) -> Result<Vec<Lit>, BlastErr> {
        let w = bits.clamp(1, MAX_BV_BITS) as usize;
        if let Some(existing) = self.var_bits.get(name) {
            if existing.len() != w {
                return Err(BlastErr::Unsupported(
                    "variable used with conflicting bit-widths",
                ));
            }
            return Ok(existing.clone());
        }
        let hint = self.hints.get(name);
        if let Some(h) = hint
            && (h.bits.clamp(1, MAX_BV_BITS) as usize) != w
        {
            return Err(BlastErr::Unsupported(
                "variable domain hint bit-width mismatch",
            ));
        }
        let mut lits = Vec::with_capacity(w);
        for i in 0..w {
            let bit_mask_i = 1u128 << i;
            let lit = if let Some(h) = hint {
                if (h.known_ones & bit_mask_i) != 0 {
                    Lit::TRUE
                } else if (h.known_zeros & bit_mask_i) != 0 {
                    Lit::FALSE
                } else {
                    self.sat.new_lit()?
                }
            } else {
                self.sat.new_lit()?
            };
            lits.push(lit);
        }
        if let Some(h) = hint {
            let full = bit_mask(h.bits);
            if h.lo_u > 0 {
                let lo_bits = Self::const_bits(h.bits, h.lo_u);
                let ok = self.bv_uge(&lits, &lo_bits)?;
                self.sat.add_clause(&[ok])?;
            }
            if h.hi_u < full {
                let hi_bits = Self::const_bits(h.bits, h.hi_u);
                let ok = self.bv_ule(&lits, &hi_bits)?;
                self.sat.add_clause(&[ok])?;
            }
            for &forb in &h.forbidden {
                let mut clause = Vec::with_capacity(w);
                for (i, &lit) in lits.iter().enumerate() {
                    if ((forb >> i) & 1) != 0 {
                        clause.push(lit.inverted());
                    } else {
                        clause.push(lit);
                    }
                }
                self.sat.add_clause(&clause)?;
            }
        }
        let _prev = self.var_bits.insert(name.to_string(), lits.clone());
        Ok(lits)
    }

    fn blast(&mut self, root: SymExprId) -> Result<Vec<Lit>, BlastErr> {
        if let Some(existing) = self.cache.get(&root) {
            return Ok(existing.clone());
        }
        let mut stack = vec![BlastFrame {
            id: root,
            ready: false,
        }];
        while let Some(frame) = stack.pop() {
            if self.cache.contains_key(&frame.id) {
                continue;
            }
            if !frame.ready {
                stack.push(BlastFrame {
                    id: frame.id,
                    ready: true,
                });
                let mut children = Vec::new();
                self.arena.get(frame.id).for_each_child(|c| {
                    if !self.cache.contains_key(&c) {
                        children.push(c);
                    }
                });
                for c in children.into_iter().rev() {
                    stack.push(BlastFrame {
                        id: c,
                        ready: false,
                    });
                }
                continue;
            }
            let node = self.arena.get(frame.id).clone();
            let out = match node {
                SymExpr::Const { bits, val } => Self::const_bits(bits, val),
                SymExpr::Var { name, bits, .. } => self.alloc_var(&name, bits)?,
                SymExpr::Unary { op, arg, .. } => {
                    let a = self.cache[&arg].clone();
                    match op {
                        SymUnaryOp::BitNot => a.into_iter().map(Lit::inverted).collect(),
                        SymUnaryOp::Neg => {
                            let inv: Vec<Lit> = a.into_iter().map(Lit::inverted).collect();
                            let zero = Self::const_bits(inv.len() as u16, 0);
                            self.bv_add(&inv, &zero, Lit::TRUE)?.bits
                        }
                        SymUnaryOp::BoolNot => {
                            let nz = self.any_bit(&a)?;
                            vec![nz.inverted()]
                        }
                    }
                }
                SymExpr::Binary { op, lhs, rhs, .. } => {
                    let l = self.cache[&lhs].clone();
                    let r = self.cache[&rhs].clone();
                    self.blast_binary(op, &l, &r)?
                }
                SymExpr::Extract { lo, bits, src } => {
                    let s = &self.cache[&src];
                    let lo_i = lo as usize;
                    let w = bits.clamp(1, MAX_BV_BITS) as usize;
                    let mut res = Vec::with_capacity(w);
                    for i in 0..w {
                        res.push(s.get(lo_i + i).copied().unwrap_or(Lit::FALSE));
                    }
                    res
                }
                SymExpr::Concat { hi, lo, bits } => {
                    let mut res = self.cache[&lo].clone();
                    res.extend_from_slice(&self.cache[&hi]);
                    res.truncate(bits.clamp(1, MAX_BV_BITS) as usize);
                    res
                }
                SymExpr::ZExt { bits, src } => {
                    let mut res = self.cache[&src].clone();
                    res.resize(bits.clamp(1, MAX_BV_BITS) as usize, Lit::FALSE);
                    res
                }
                SymExpr::SExt { bits, src } => {
                    let mut res = self.cache[&src].clone();
                    let sign = res.last().copied().unwrap_or(Lit::FALSE);
                    res.resize(bits.clamp(1, MAX_BV_BITS) as usize, sign);
                    res
                }
                SymExpr::Ite {
                    cond,
                    then_val,
                    else_val,
                    ..
                } => {
                    let c_bits = self.cache[&cond].clone();
                    let c = self.any_bit(&c_bits)?;
                    let t = self.cache[&then_val].clone();
                    let e = self.cache[&else_val].clone();
                    self.bv_ite(c, &t, &e)?
                }
                SymExpr::ArrayVar { .. } | SymExpr::Select { .. } | SymExpr::Store { .. } => {
                    return Err(BlastErr::Unsupported("array nodes unsupported"));
                }
            };
            let _prev = self.cache.insert(frame.id, out);
        }
        Ok(self.cache[&root].clone())
    }

    fn blast_binary(
        &mut self,
        op: SymBinaryOp,
        l: &[Lit],
        r: &[Lit],
    ) -> Result<Vec<Lit>, BlastErr> {
        let w = l.len().max(r.len()).clamp(1, MAX_BV_BITS as usize);
        let mut la = l.to_vec();
        la.resize(w, Lit::FALSE);
        let mut rb = r.to_vec();
        rb.resize(w, Lit::FALSE);
        match op {
            SymBinaryOp::Add => Ok(self.bv_add(&la, &rb, Lit::FALSE)?.bits),
            SymBinaryOp::Sub => Ok(self.bv_sub(&la, &rb)?),
            SymBinaryOp::Mul => self.bv_mul(&la, &rb),
            SymBinaryOp::UDiv => Ok(self.bv_udiv_rem(&la, &rb)?.quot),
            SymBinaryOp::URem => Ok(self.bv_udiv_rem(&la, &rb)?.rem),
            SymBinaryOp::SDiv => self.bv_sdiv(&la, &rb),
            SymBinaryOp::SRem => self.bv_srem(&la, &rb),
            SymBinaryOp::BitAnd => {
                let mut out = Vec::with_capacity(w);
                for i in 0..w {
                    out.push(self.sat.mk_and(la[i], rb[i])?);
                }
                Ok(out)
            }
            SymBinaryOp::BitOr => {
                let mut out = Vec::with_capacity(w);
                for i in 0..w {
                    out.push(self.sat.mk_or(la[i], rb[i])?);
                }
                Ok(out)
            }
            SymBinaryOp::BitXor => {
                let mut out = Vec::with_capacity(w);
                for i in 0..w {
                    out.push(self.sat.mk_xor(la[i], rb[i])?);
                }
                Ok(out)
            }
            SymBinaryOp::Shl => self.bv_shl(&la, &rb),
            SymBinaryOp::LShr => self.bv_shr(&la, &rb, Lit::FALSE),
            SymBinaryOp::AShr => {
                let sign = la[w - 1];
                self.bv_shr(&la, &rb, sign)
            }
            SymBinaryOp::Eq => Ok(vec![self.bv_eq(&la, &rb)?]),
            SymBinaryOp::Ne => Ok(vec![self.bv_eq(&la, &rb)?.inverted()]),
            SymBinaryOp::ULt => Ok(vec![self.bv_ult(&la, &rb)?]),
            SymBinaryOp::ULe => Ok(vec![self.bv_ule(&la, &rb)?]),
            SymBinaryOp::UGt => Ok(vec![self.bv_ult(&rb, &la)?]),
            SymBinaryOp::UGe => Ok(vec![self.bv_uge(&la, &rb)?]),
            SymBinaryOp::SLt => Ok(vec![self.bv_slt(&la, &rb)?]),
            SymBinaryOp::SLe => Ok(vec![self.bv_slt(&rb, &la)?.inverted()]),
            SymBinaryOp::SGt => Ok(vec![self.bv_slt(&rb, &la)?]),
            SymBinaryOp::SGe => Ok(vec![self.bv_slt(&la, &rb)?.inverted()]),
            SymBinaryOp::BoolAnd => {
                let ln = self.any_bit(&la)?;
                let rn = self.any_bit(&rb)?;
                Ok(vec![self.sat.mk_and(ln, rn)?])
            }
            SymBinaryOp::BoolOr => {
                let ln = self.any_bit(&la)?;
                let rn = self.any_bit(&rb)?;
                Ok(vec![self.sat.mk_or(ln, rn)?])
            }
        }
    }

    fn any_bit(&mut self, bits: &[Lit]) -> Result<Lit, BlastErr> {
        let mut acc = Lit::FALSE;
        for &b in bits {
            if b == Lit::TRUE {
                return Ok(Lit::TRUE);
            }
            acc = self.sat.mk_or(acc, b)?;
        }
        Ok(acc)
    }

    fn bv_ite(&mut self, cond: Lit, t: &[Lit], e: &[Lit]) -> Result<Vec<Lit>, BlastErr> {
        let w = t.len().max(e.len());
        let mut out = Vec::with_capacity(w);
        for i in 0..w {
            let ti = t.get(i).copied().unwrap_or(Lit::FALSE);
            let ei = e.get(i).copied().unwrap_or(Lit::FALSE);
            out.push(self.sat.mk_ite(cond, ti, ei)?);
        }
        Ok(out)
    }

    fn bv_add(&mut self, a: &[Lit], b: &[Lit], cin: Lit) -> Result<BvAddResult, BlastErr> {
        let w = a.len();
        let mut bits = Vec::with_capacity(w);
        let mut carry = cin;
        for i in 0..w {
            let step = self.sat.mk_full_adder(a[i], b[i], carry)?;
            bits.push(step.sum);
            carry = step.carry;
        }
        Ok(BvAddResult {
            bits,
            carry_out: carry,
        })
    }

    fn bv_sub(&mut self, a: &[Lit], b: &[Lit]) -> Result<Vec<Lit>, BlastErr> {
        let inv: Vec<Lit> = b.iter().copied().map(Lit::inverted).collect();
        Ok(self.bv_add(a, &inv, Lit::TRUE)?.bits)
    }

    fn bv_neg(&mut self, a: &[Lit]) -> Result<Vec<Lit>, BlastErr> {
        let inv: Vec<Lit> = a.iter().copied().map(Lit::inverted).collect();
        let zero = vec![Lit::FALSE; a.len()];
        Ok(self.bv_add(&inv, &zero, Lit::TRUE)?.bits)
    }

    fn bv_eq(&mut self, a: &[Lit], b: &[Lit]) -> Result<Lit, BlastErr> {
        let mut diff = Lit::FALSE;
        for (&ai, &bi) in a.iter().zip(b.iter()) {
            let x = self.sat.mk_xor(ai, bi)?;
            if x == Lit::TRUE {
                return Ok(Lit::FALSE);
            }
            diff = self.sat.mk_or(diff, x)?;
        }
        Ok(diff.inverted())
    }

    fn bv_ult(&mut self, a: &[Lit], b: &[Lit]) -> Result<Lit, BlastErr> {
        let inv: Vec<Lit> = b.iter().copied().map(Lit::inverted).collect();
        Ok(self.bv_add(a, &inv, Lit::TRUE)?.carry_out.inverted())
    }

    fn bv_ule(&mut self, a: &[Lit], b: &[Lit]) -> Result<Lit, BlastErr> {
        Ok(self.bv_ult(b, a)?.inverted())
    }

    fn bv_uge(&mut self, a: &[Lit], b: &[Lit]) -> Result<Lit, BlastErr> {
        Ok(self.bv_ult(a, b)?.inverted())
    }

    fn bv_slt(&mut self, a: &[Lit], b: &[Lit]) -> Result<Lit, BlastErr> {
        let mut sa = a.to_vec();
        let mut sb = b.to_vec();
        if let Some(last) = sa.last_mut() {
            *last = last.inverted();
        }
        if let Some(last) = sb.last_mut() {
            *last = last.inverted();
        }
        self.bv_ult(&sa, &sb)
    }

    fn is_all_const(bits: &[Lit]) -> bool {
        bits.iter().all(|&l| l == Lit::TRUE || l == Lit::FALSE)
    }

    fn bv_mul(&mut self, a: &[Lit], b: &[Lit]) -> Result<Vec<Lit>, BlastErr> {
        let w = a.len();
        let (lhs, rhs) = if Self::is_all_const(a) && !Self::is_all_const(b) {
            (b, a)
        } else {
            (a, b)
        };
        let both_sym = !Self::is_all_const(lhs) && !Self::is_all_const(rhs);
        if both_sym && w > self.sat.budget.max_mul_bits as usize {
            return Err(BlastErr::Budget("multiply width exceeds bit-blast cap"));
        }
        let mut acc = vec![Lit::FALSE; w];
        for (i, &ri) in rhs.iter().enumerate() {
            if ri == Lit::FALSE {
                continue;
            }
            let mut partial = vec![Lit::FALSE; w];
            for j in 0..(w - i) {
                partial[i + j] = self.sat.mk_and(lhs[j], ri)?;
            }
            acc = self.bv_add(&acc, &partial, Lit::FALSE)?.bits;
        }
        Ok(acc)
    }

    fn bv_shl(&mut self, a: &[Lit], amt: &[Lit]) -> Result<Vec<Lit>, BlastErr> {
        let w = a.len();
        let mut cur = a.to_vec();
        let mut stage = 1usize;
        let mut bit_idx = 0usize;
        while stage < w && bit_idx < amt.len() {
            let sel = amt[bit_idx];
            if sel != Lit::FALSE {
                let mut shifted = Vec::with_capacity(w);
                for i in 0..w {
                    let lo = if i >= stage {
                        cur[i - stage]
                    } else {
                        Lit::FALSE
                    };
                    shifted.push(self.sat.mk_ite(sel, lo, cur[i])?);
                }
                cur = shifted;
            }
            stage <<= 1;
            bit_idx += 1;
        }
        let w_const = Self::const_bits(w as u16, w as u128);
        let overflow = self.bv_uge(amt, &w_const)?;
        let zero = vec![Lit::FALSE; w];
        self.bv_ite(overflow, &zero, &cur)
    }

    fn bv_shr(&mut self, a: &[Lit], amt: &[Lit], fill: Lit) -> Result<Vec<Lit>, BlastErr> {
        let w = a.len();
        let mut cur = a.to_vec();
        let mut stage = 1usize;
        let mut bit_idx = 0usize;
        while stage < w && bit_idx < amt.len() {
            let sel = amt[bit_idx];
            if sel != Lit::FALSE {
                let mut shifted = Vec::with_capacity(w);
                for i in 0..w {
                    let hi = if i + stage < w { cur[i + stage] } else { fill };
                    shifted.push(self.sat.mk_ite(sel, hi, cur[i])?);
                }
                cur = shifted;
            }
            stage <<= 1;
            bit_idx += 1;
        }
        let w_const = Self::const_bits(w as u16, w as u128);
        let overflow = self.bv_uge(amt, &w_const)?;
        let filled = vec![fill; w];
        self.bv_ite(overflow, &filled, &cur)
    }

    fn bv_udiv_rem(&mut self, num: &[Lit], den: &[Lit]) -> Result<BvDivResult, BlastErr> {
        let w = num.len();
        if w > self.sat.budget.max_div_bits as usize {
            return Err(BlastErr::Budget("division width exceeds bit-blast cap"));
        }
        let mut rem = vec![Lit::FALSE; w + 1];
        let mut den_ext = den.to_vec();
        den_ext.push(Lit::FALSE);
        let mut quot = vec![Lit::FALSE; w];
        for i in (0..w).rev() {
            for k in (1..=w).rev() {
                rem[k] = rem[k - 1];
            }
            rem[0] = num[i];
            let ge = self.bv_uge(&rem, &den_ext)?;
            let diff = self.bv_sub(&rem, &den_ext)?;
            rem = self.bv_ite(ge, &diff, &rem)?;
            quot[i] = ge;
        }
        rem.truncate(w);
        let den_nz = self.any_bit(den)?;
        let all_ones = vec![Lit::TRUE; w];
        let final_q = self.bv_ite(den_nz, &quot, &all_ones)?;
        let final_r = self.bv_ite(den_nz, &rem, num)?;
        Ok(BvDivResult {
            quot: final_q,
            rem: final_r,
        })
    }

    fn bv_sdiv(&mut self, num: &[Lit], den: &[Lit]) -> Result<Vec<Lit>, BlastErr> {
        let w = num.len();
        let sn = num[w - 1];
        let sd = den[w - 1];
        let neg_n = self.bv_neg(num)?;
        let neg_d = self.bv_neg(den)?;
        let abs_n = self.bv_ite(sn, &neg_n, num)?;
        let abs_d = self.bv_ite(sd, &neg_d, den)?;
        let dm = self.bv_udiv_rem(&abs_n, &abs_d)?;
        let neg_q = self.bv_neg(&dm.quot)?;
        let diff_sign = self.sat.mk_xor(sn, sd)?;
        let signed_q = self.bv_ite(diff_sign, &neg_q, &dm.quot)?;
        let den_nz = self.any_bit(den)?;
        let one = Self::const_bits(w as u16, 1);
        let all_ones = vec![Lit::TRUE; w];
        let div_zero = self.bv_ite(sn, &one, &all_ones)?;
        self.bv_ite(den_nz, &signed_q, &div_zero)
    }

    fn bv_srem(&mut self, num: &[Lit], den: &[Lit]) -> Result<Vec<Lit>, BlastErr> {
        let w = num.len();
        let sn = num[w - 1];
        let sd = den[w - 1];
        let neg_n = self.bv_neg(num)?;
        let neg_d = self.bv_neg(den)?;
        let abs_n = self.bv_ite(sn, &neg_n, num)?;
        let abs_d = self.bv_ite(sd, &neg_d, den)?;
        let dm = self.bv_udiv_rem(&abs_n, &abs_d)?;
        let neg_r = self.bv_neg(&dm.rem)?;
        let signed_r = self.bv_ite(sn, &neg_r, &dm.rem)?;
        let den_nz = self.any_bit(den)?;
        self.bv_ite(den_nz, &signed_r, num)
    }

    fn run(mut self, constraints: &[SymExprId]) -> BitBlastOutcome {
        for &cid in constraints {
            let bits = match self.blast(cid) {
                Ok(b) => b,
                Err(BlastErr::Budget(msg) | BlastErr::Unsupported(msg)) => {
                    return BitBlastOutcome::Unknown(msg);
                }
            };
            let nz = match self.any_bit(&bits) {
                Ok(l) => l,
                Err(BlastErr::Budget(msg) | BlastErr::Unsupported(msg)) => {
                    return BitBlastOutcome::Unknown(msg);
                }
            };
            if let Err(BlastErr::Budget(msg) | BlastErr::Unsupported(msg)) =
                self.sat.add_clause(&[nz])
            {
                return BitBlastOutcome::Unknown(msg);
            }
            if self.sat.unsat {
                return BitBlastOutcome::Unsat;
            }
        }
        let var_bits = self.var_bits;
        match self.sat.solve() {
            SatOutcome::Unsat => BitBlastOutcome::Unsat,
            SatOutcome::Unknown(msg) => BitBlastOutcome::Unknown(msg),
            SatOutcome::Sat(assigns) => {
                let mut model = BTreeMap::new();
                for (name, lits) in &var_bits {
                    let mut val = 0u128;
                    for (i, &lit) in lits.iter().enumerate() {
                        let raw = assigns.get(lit.var()).copied().unwrap_or(false);
                        let bit = if lit.is_neg() { !raw } else { raw };
                        if bit {
                            val |= 1u128 << i;
                        }
                    }
                    let _prev = model.insert(name.clone(), val);
                }
                BitBlastOutcome::Sat(model)
            }
        }
    }
}

/// Bit-blast `constraints` under optional `hints` and solve using the 2WL CDCL SAT solver.
pub(crate) fn solve_bitblasted(
    arena: &SymArena,
    constraints: &[SymExprId],
    hints: &BTreeMap<String, BlastDomainHint>,
    budget: SatBudget,
) -> BitBlastOutcome {
    BitBlaster::new(arena, hints, budget).run(constraints)
}

//! Call operand assembly, stack extrapop, PLT/GOT tail-call detection, and return-terminator
//! lowering extracted from [`crate::lower`] to keep module sizes well below the LOC cap.

use gndli_core::{
    Address, ArchId, ProgramView, SymbolKind, TypeDef, TypeId, TypeStore, new_fast_set,
};

use crate::ir::{
    BinaryOp, CallTarget, EffectId, EffectOp, ExprId, MemVer, PureExpr, Terminator, ValueId,
};
use crate::lower::LowerCtx;
use crate::lower_util::{CcRole, collect_cc_registers, vn_bits};

/// Return `true` if `tid` is an AAPCS64 Homogeneous Floating-point Aggregate (HFA): a struct
/// or array whose flattened non-empty scalar leaves are 1..=4 identical floating-point types
/// (which AAPCS64 returns in `s0..s3`/`d0..d3`/`q0..q3`, NOT via the hidden `x8` `sret` pointer).
#[must_use]
pub fn is_aarch64_hfa(store: &TypeStore, tid: TypeId) -> bool {
    fn collect(
        store: &TypeStore,
        tid: TypeId,
        elem_bits: &mut Option<u32>,
        count: &mut usize,
        depth: usize,
    ) -> bool {
        if depth > 8 || *count > 4 {
            return false;
        }
        let r = store.resolve_typedefs(tid).unwrap_or(tid);
        match store.get(r) {
            Some(TypeDef::Float { bits }) if matches!(*bits, 16 | 32 | 64 | 128) => {
                match *elem_bits {
                    None => *elem_bits = Some(*bits),
                    Some(prev) if prev != *bits => return false,
                    _ => {}
                }
                *count += 1;
                *count <= 4
            }
            Some(TypeDef::Array { elem, len }) => {
                if *len == 0 || *len > 4 {
                    return false;
                }
                for _ in 0..*len {
                    if !collect(store, *elem, elem_bits, count, depth + 1) {
                        return false;
                    }
                }
                true
            }
            Some(TypeDef::Struct { fields, .. }) => {
                if fields.is_empty() {
                    return false;
                }
                for f in fields {
                    if !collect(store, f.ty, elem_bits, count, depth + 1) {
                        return false;
                    }
                }
                true
            }
            _ => false,
        }
    }
    let mut elem_bits = None;
    let mut count = 0usize;
    collect(store, tid, &mut elem_bits, &mut count, 0) && (1..=4).contains(&count)
}

/// Return `true` if `addr` points directly to a known PLT stub or imported/external function
/// thunk (distinct from `current_entry`) so an unconditional jump becomes a tail call.
pub(crate) fn is_plt_or_thunk_target(
    view: &ProgramView,
    current_entry: Address,
    addr: Address,
) -> bool {
    if addr == current_entry {
        return false;
    }
    if view.function_at(addr).is_some_and(|f| f.is_thunk) {
        return true;
    }
    if view
        .segment_at(addr)
        .is_some_and(|s| s.name.contains("plt"))
    {
        return true;
    }
    view.symbols_at(addr)
        .iter()
        .any(|s| s.kind == SymbolKind::Import)
}

/// If `effects` immediately loaded `target_expr` from a constant GOT slot carrying a dynamic
/// function/import relocation (e.g. `jmp *foo@GOTPCREL(%rip)` inside an inlined PLT stub),
/// return the GOT slot address or PLT stub entry `inst_addr` so the indirect jump can be
/// emitted as a tail call rather than dropped as an unresolved indirect jump.
pub(crate) fn is_got_tail_jump(
    ctx: &LowerCtx<'_>,
    inst_addr: Address,
    target_expr: ExprId,
    effects: &[EffectId],
) -> bool {
    if is_plt_or_thunk_target(ctx.view, ctx.lifted.entry, inst_addr) {
        return true;
    }
    let Some(&PureExpr::Value(mut tv)) = ctx.func.exprs.get(target_expr.index()) else {
        return false;
    };
    for &eid in effects.iter().rev().take(12) {
        match ctx.func.effects.get(eid.index()) {
            Some(EffectOp::Assign { dst, expr }) if *dst == tv => {
                if let Some(&PureExpr::Value(src)) = ctx.func.exprs.get(expr.index()) {
                    tv = src;
                } else {
                    break;
                }
            }
            Some(EffectOp::Load { dst, addr, .. }) if *dst == tv => {
                if let Some(got_off) = const_addr_of_expr(ctx, *addr, effects, 8) {
                    let got_addr = Address::new(inst_addr.space, got_off);
                    let has_fn_reloc = ctx.view.relocations().any(|r| {
                        r.addr == got_addr
                            && r.target_symbol.is_some_and(|sid| {
                                ctx.view.symbol(sid).is_some_and(|sym| {
                                    !sym.name.is_empty()
                                        && (matches!(
                                            sym.kind,
                                            SymbolKind::Function | SymbolKind::Import
                                        ) || r.kind.contains("JUMP_SLOT")
                                            || r.kind.contains("GLOB_DAT"))
                                })
                            })
                    });
                    if has_fn_reloc {
                        return true;
                    }
                }
                break;
            }
            _ => {}
        }
    }
    false
}

fn const_addr_of_expr(
    ctx: &LowerCtx<'_>,
    id: ExprId,
    effects: &[EffectId],
    depth: usize,
) -> Option<u64> {
    if depth == 0 {
        return None;
    }
    match ctx.func.exprs.get(id.index())? {
        PureExpr::Const { value, .. } => u64::try_from(*value).ok(), // HYGIENE: out-of-range offset returns None
        PureExpr::GlobalAddr { addr, .. } => Some(addr.offset),
        PureExpr::Cast { src, .. } => const_addr_of_expr(ctx, *src, effects, depth - 1),
        PureExpr::Binary {
            op: BinaryOp::Add,
            lhs,
            rhs,
            ..
        } => {
            let l = const_addr_of_expr(ctx, *lhs, effects, depth - 1)?;
            let r = const_addr_of_expr(ctx, *rhs, effects, depth - 1)?;
            Some(l.wrapping_add(r))
        }
        PureExpr::Binary {
            op: BinaryOp::Sub,
            lhs,
            rhs,
            ..
        } => {
            let l = const_addr_of_expr(ctx, *lhs, effects, depth - 1)?;
            let r = const_addr_of_expr(ctx, *rhs, effects, depth - 1)?;
            Some(l.wrapping_sub(r))
        }
        PureExpr::Value(v) => {
            for &eid in effects.iter().rev().take(12) {
                if let Some(EffectOp::Assign { dst, expr }) = ctx.func.effects.get(eid.index())
                    && dst == v
                {
                    return const_addr_of_expr(ctx, *expr, effects, depth - 1);
                }
            }
            None
        }
        _ => None,
    }
}

/// Return `true` when `tid` is a non-HFA composite type strictly larger than 16 bytes, which
/// AAPCS64 (§6.8.2 B.4/C.6) passes indirectly by reference (pointer to caller-allocated copy)
/// in a single general-purpose register slot.
#[must_use]
pub fn is_aarch64_byref_agg(store: &gndli_core::TypeStore, tid: gndli_core::TypeId) -> bool {
    const AAPCS64_MAX_INLINE_AGG: u64 = 16;
    let r = store.resolve_typedefs(tid).unwrap_or(tid);
    matches!(
        store.get(r),
        Some(TypeDef::Struct { .. } | TypeDef::Union { .. })
    ) && !is_aarch64_hfa(store, r)
        && matches!(store.size_of(r), Ok(Some(sz)) if sz > AAPCS64_MAX_INLINE_AGG)
}

impl LowerCtx<'_> {
    pub(crate) fn build_call_operands(
        &mut self,
        target: Option<Address>,
    ) -> (Vec<ExprId>, Vec<ValueId>) {
        let proto = target
            .and_then(|a| self.view.function_at(a))
            .and_then(|f| f.signature)
            .and_then(|tid| self.view.types().resolve_typedefs(tid).ok()) // HYGIENE: unresolved callee prototype falls back to CC heuristic
            .and_then(|tid| self.view.get_type(tid))
            .and_then(|td| match td {
                TypeDef::FuncProto {
                    ret,
                    params,
                    variadic,
                    ..
                } if !self.is_aggregate_type(*ret)
                    && params.iter().all(|p| !self.is_aggregate_type(p.ty)) =>
                {
                    Some((
                        *ret,
                        params.iter().map(|p| p.ty).collect::<Vec<_>>(),
                        *variadic,
                    ))
                }
                _ => None,
            });

        let aarch64_sret = self.info.arch == ArchId::Aarch64
            && target
                .and_then(|a| self.view.function_at(a))
                .and_then(|f| f.signature)
                .and_then(|tid| self.view.types().resolve_typedefs(tid).ok()) // HYGIENE: unresolved callee prototype falls back to CC heuristic
                .and_then(|tid| self.view.get_type(tid))
                .is_some_and(|td| match td {
                    TypeDef::FuncProto {
                        ret,
                        params,
                        variadic: false,
                        ..
                    } => {
                        let store = self.view.types();
                        self.is_aggregate_type(*ret)
                            && !is_aarch64_hfa(store, *ret)
                            && params.iter().all(|p| {
                                !self.is_aggregate_type(p.ty) || is_aarch64_byref_agg(store, p.ty)
                            })
                            && matches!(store.size_of(*ret), Ok(Some(sz)) if sz > 16)
                    }
                    _ => false,
                });

        let mut args = Vec::new();
        let param_banks = collect_cc_registers(self.info, self.default_cc(), CcRole::Params);
        let mut seen = new_fast_set();
        if aarch64_sret && let Some(x8_vn) = self.info.registers.varnode_by_name("x8") {
            let canon = crate::lower_util::canonical_reg(self.info, x8_vn);
            if seen.insert(canon) {
                let vid = self.get_or_create_reg_var(canon);
                args.push(self.func.value_expr(vid));
            }
        }
        match &proto {
            Some((_, param_tys, variadic)) => {
                // Win64 x64 ABI assigns integer and float arguments to shared positional slots
                // (`(RCX|XMM0)`, `(RDX|XMM1)`, `(R8|XMM2)`, `(R9|XMM3)`), so float param 0 consumes
                // slot 0 and places integer param 1 in `RDX` (not `RCX`).
                let rcx_first = param_banks.int.first().is_some_and(|&vn| {
                    self.info
                        .registers
                        .enclosing(vn)
                        .is_some_and(|r| r.name.eq_ignore_ascii_case("rcx"))
                });
                let shared_slots = self.info.arch == ArchId::X86_64
                    && (self
                        .default_cc()
                        .is_some_and(|p| crate::lower_util::is_win64_cc_name(&p.name))
                        || rcx_first);
                let (mut i_idx, mut f_idx) = (0usize, 0usize);
                for (pos, &tid) in param_tys.iter().enumerate() {
                    let slot = if self.is_float_type(tid) {
                        if shared_slots {
                            param_banks.float.get(pos).copied()
                        } else {
                            let v = param_banks.float.get(f_idx).copied();
                            f_idx += 1;
                            v
                        }
                    } else if shared_slots {
                        param_banks.int.get(pos).copied()
                    } else {
                        let v = param_banks.int.get(i_idx).copied();
                        i_idx += 1;
                        v
                    };
                    if let Some(canon) = slot
                        && seen.insert(canon)
                    {
                        let vid = self.get_or_create_reg_var(canon);
                        args.push(self.func.value_expr(vid));
                    }
                }
                if *variadic {
                    for &canon in param_banks.int.iter().chain(&param_banks.float) {
                        if (self.written_regs.contains(&canon) || self.read_regs.contains(&canon))
                            && seen.insert(canon)
                        {
                            let vid = self.get_or_create_reg_var(canon);
                            args.push(self.func.value_expr(vid));
                        }
                    }
                }
            }
            None => {
                let int_end = if target.is_none() {
                    param_banks
                        .int
                        .iter()
                        .take(8)
                        .rposition(|c| self.written_regs.contains(c) || self.read_regs.contains(c))
                        .map_or(0, |i| i + 1)
                } else {
                    param_banks.int.len().min(8)
                };
                for &canon in &param_banks.int[..int_end] {
                    if (target.is_none() || self.written_regs.contains(&canon))
                        && seen.insert(canon)
                    {
                        let vid = self.get_or_create_reg_var(canon);
                        args.push(self.func.value_expr(vid));
                    }
                }
                for &canon in param_banks.float.iter().take(8) {
                    if self.written_regs.contains(&canon) && seen.insert(canon) {
                        let vid = self.get_or_create_reg_var(canon);
                        args.push(self.func.value_expr(vid));
                    }
                }
            }
        }

        let mut rets = Vec::new();
        let ret_tid = proto.as_ref().map(|(r, _, _)| *r);
        let ret_is_void = ret_tid.is_some_and(|tid| {
            self.view
                .get_type(tid)
                .is_some_and(|td| matches!(td, TypeDef::Void))
        });
        if !ret_is_void {
            let ret_banks = collect_cc_registers(self.info, self.default_cc(), CcRole::Returns);
            let prefer_float = ret_tid.is_some_and(|tid| self.is_float_type(tid));
            let (primary, secondary) = if prefer_float {
                (&ret_banks.float, &ret_banks.int)
            } else {
                (&ret_banks.int, &ret_banks.float)
            };
            let word_bytes = u64::from(self.func.addr_bits / 8).max(1);
            let max_primary_rets = match ret_tid {
                Some(tid) => match self.view.types().size_of(tid) {
                    Ok(Some(sz)) if sz <= word_bytes => 1,
                    Ok(_) => 2,
                    Err(_err) => 2,
                },
                None => 2,
            };
            let mut seen_r = new_fast_set();
            for (idx, &canon) in primary.iter().enumerate() {
                if (idx == 0 || self.read_regs.contains(&canon)) && seen_r.insert(canon) {
                    rets.push(self.get_or_create_reg_var(canon));
                }
                if rets.len() >= max_primary_rets {
                    break;
                }
            }
            if ret_tid.is_none() && rets.len() < 2 {
                for &canon in secondary.iter().take(1) {
                    if self.read_regs.contains(&canon) && seen_r.insert(canon) {
                        rets.push(self.get_or_create_reg_var(canon));
                    }
                }
            }
        }

        (args, rets)
    }

    pub(crate) fn emit_extrapop(&mut self, origin: Option<Address>, effects: &mut Vec<EffectId>) {
        let ep = self.func.extrapop;
        let Some(sp) = self.func.sp_reg else {
            return;
        };
        if ep == 0 || ep.unsigned_abs() > 4096 {
            return;
        }
        let sp_var = self.get_or_create_reg_var(sp);
        let bits = vn_bits(sp);
        let cur = self.func.value_expr(sp_var);
        let delta = if self.func.stack_growth_positive {
            -ep
        } else {
            ep
        };
        let imm = self.func.const_expr(bits, delta as i128 as u128);
        let next = self.func.alloc_expr(PureExpr::Binary {
            op: BinaryOp::Add,
            bits,
            lhs: cur,
            rhs: imm,
        });
        let eid = self.func.alloc_effect(
            EffectOp::Assign {
                dst: sp_var,
                expr: next,
            },
            origin,
        );
        effects.push(eid);
    }

    pub(crate) fn emit_direct_tail_call(
        &mut self,
        target_addr: Address,
        origin: Option<Address>,
        effects: &mut Vec<EffectId>,
    ) -> Terminator {
        let (args, rets) = self.build_call_operands(Some(target_addr));
        let eid = self.func.alloc_effect(
            EffectOp::Call {
                target: CallTarget::Direct(target_addr),
                args,
                rets,
                in_mem: MemVer(0),
                out_mem: MemVer(0),
            },
            origin,
        );
        effects.push(eid);
        self.make_return_terminator()
    }

    pub(crate) fn make_return_terminator(&mut self) -> Terminator {
        let ret_banks = collect_cc_registers(self.info, self.default_cc(), CcRole::Returns);
        let ret_tid = self
            .view
            .function_at(self.lifted.entry)
            .and_then(|f| f.signature)
            .and_then(|tid| self.view.types().resolve_typedefs(tid).ok()) // HYGIENE: unresolved signature falls back to integer-first return bank
            .and_then(|tid| self.view.get_type(tid))
            .and_then(|td| match td {
                TypeDef::FuncProto { ret, .. } => Some(*ret),
                _ => None,
            });
        let prefer_float = ret_tid.is_some_and(|r| self.is_float_type(r));
        // On 32-bit ISAs, 64-bit integer/aggregate returns span two GP return registers (`r0:r1`,
        // `eax:edx`, `a0:a1`). Include both registers so every early-return path keeps the high word.
        let want_pair = !prefer_float
            && self.func.addr_bits == 32
            && ret_tid.is_some_and(|r| matches!(self.view.types().size_of(r), Ok(Some(8))));
        let (first, second) = if prefer_float {
            (ret_banks.float, ret_banks.int)
        } else {
            (ret_banks.int, ret_banks.float)
        };
        let mut vals = Vec::new();
        if want_pair {
            let mut seen = new_fast_set();
            for &canon in first.iter().take(2) {
                if seen.insert(canon) {
                    let vid = self.get_or_create_reg_var(canon);
                    vals.push(self.func.value_expr(vid));
                }
            }
            if !vals.is_empty() {
                return Terminator::Return(vals);
            }
        }
        for canon in first.into_iter().chain(second) {
            if self.written_regs.contains(&canon) {
                let vid = self.get_or_create_reg_var(canon);
                vals.push(self.func.value_expr(vid));
                break;
            }
        }
        Terminator::Return(vals)
    }
}

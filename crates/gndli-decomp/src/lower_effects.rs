//! Effect, memory-access, call, and return lowering for [`LowerCtx`].

use std::collections::BTreeSet;

use gndli_core::Address;
use gndli_ir::{CallTarget, EffectId, EffectOp, ExprId, MidBlock, PureExpr, ValueId};

use crate::ast::{
    AstExpr, AstExprKind, AstStmt, AstStmtKind, AstType, AstUnaryOp, sanitize_c_ident,
};
use crate::calls::{recover_variadic_args, resolve_known_proto, variadic_fmt_arg_index};
use crate::export_rodata::{is_mapping_symbol, is_mapping_symbol_name};
use crate::lower_ast::LowerCtx;
use crate::lower_fields::{
    default_ast_arg, ensure_struct_ptr_base, find_nested_struct_field, make_member_expr,
    resolve_got_func_symbol, resolve_plt_symbol_name,
};
use crate::lower_float::{
    as_float_bits, coerce_float_assign, float_to_int_bits, lower_sse_shuffle,
};

impl LowerCtx<'_> {
    pub(crate) fn lower_effect(&mut self, eid: EffectId, block: &MidBlock) -> Option<AstStmt> {
        let eff = self.func.effects.get(eid.index())?;
        let origin = self
            .func
            .origin_addrs
            .get(eid.index())
            .copied()
            .flatten()
            .or_else(|| Some(block.origin_range.start_addr()));

        match eff {
            EffectOp::Nop => None,
            EffectOp::Assign { dst, expr } => {
                let info = self.func.values.get(dst.index())?;
                if info.is_implied() || self.suppressed_values.contains(dst) {
                    return None;
                }
                // Skip dead SP/FP/PC bookkeeping, but ALWAYS emit actively used explicit SP/FP
                // values (e.g. `rbp = rsp - 8` referenced by indexed unpromoted stack arrays, or
                // `RBP` used as a GP register under `-fomit-frame-pointer`).
                let uses = self.use_counts.get(dst).copied().unwrap_or(0);
                let is_sp_or_fp = info.source.is_some()
                    && (info.source == self.func.sp_reg || info.source == self.func.fp_reg);
                if (is_sp_or_fp && uses == 0)
                    || info
                        .source
                        .is_some_and(|vn| self.isa.info().pc_varnode().is_some_and(|pc| pc == vn))
                {
                    return None;
                }
                // Track latest write to return register(s) for fallback `Return([])` & 32-bit split ret.
                let ret_idx = info
                    .source
                    .and_then(|vn| self.abi.int_ret_index(self.isa, vn));
                let is_ret_reg = ret_idx == Some(0)
                    || (ret_idx == Some(1)
                        && self.is_pair_return_ty(&self.proto.ret_ty, self.proto.ret_type_id));
                if ret_idx == Some(0) {
                    self.last_ret_val = Some(*dst);
                } else if ret_idx == Some(1) {
                    self.last_ret_hi_val = Some(*dst);
                }
                if uses == 0 && !(is_ret_reg && self.has_empty_return) {
                    return None;
                }
                // Skip restoring an `unaffected` register from its own saved slot/value.
                if info
                    .source
                    .is_some_and(|vn| self.abi.is_unaffected_varnode(self.isa, vn))
                    && uses == 0
                {
                    return None;
                }
                let name = self.value_names.get(dst)?.clone();
                let (ty, tid) = self.value_ty(*dst);
                let rhs = coerce_float_assign(
                    self.lower_expr(*expr, origin, 0, &mut BTreeSet::new()),
                    &ty,
                    origin,
                );
                Some(AstStmt::new(
                    AstStmtKind::Assign {
                        lhs: AstExpr::var(name, ty, origin).with_type_id(tid),
                        rhs,
                    },
                    origin,
                ))
            }
            EffectOp::LoadSlot { dst, slot, .. } => {
                if self.callee_saved_slots.contains(slot) {
                    self.suppressed_values.insert(*dst);
                    return None;
                }
                let info = self.func.values.get(dst.index())?;
                if info.is_implied() {
                    return None;
                }
                let ret_idx = info
                    .source
                    .and_then(|vn| self.abi.int_ret_index(self.isa, vn));
                let is_ret_reg = ret_idx == Some(0)
                    || (ret_idx == Some(1)
                        && self.is_pair_return_ty(&self.proto.ret_ty, self.proto.ret_type_id));
                if ret_idx == Some(0) {
                    self.last_ret_val = Some(*dst);
                } else if ret_idx == Some(1) {
                    self.last_ret_hi_val = Some(*dst);
                }
                let uses = self.use_counts.get(dst).copied().unwrap_or(0);
                if uses == 0 && !(is_ret_reg && self.has_empty_return) {
                    return None;
                }
                let dst_name = self.value_names.get(dst)?.clone();
                let (dty, dtid) = self.value_ty(*dst);
                let rhs = self.lower_load_slot_rhs(*slot, &dty, origin)?;
                Some(AstStmt::new(
                    AstStmtKind::Assign {
                        lhs: AstExpr::var(dst_name, dty, origin).with_type_id(dtid),
                        rhs,
                    },
                    origin,
                ))
            }
            EffectOp::StoreSlot { slot, val, .. } => {
                if self.callee_saved_slots.contains(slot) {
                    return None;
                }
                let slot_name = self.slot_names.get(slot)?.clone();
                let sty = self
                    .local_decls
                    .get(&slot_name)
                    .map_or_else(|| AstType::uint(self.abi.ptr_bits), |v| v.ty.clone());
                let rhs = coerce_float_assign(
                    self.lower_expr(*val, origin, 0, &mut BTreeSet::new()),
                    &sty,
                    origin,
                );
                Some(AstStmt::new(
                    AstStmtKind::Assign {
                        lhs: AstExpr::var(slot_name, sty, origin),
                        rhs,
                    },
                    origin,
                ))
            }
            EffectOp::Load {
                dst, addr, size, ..
            } => {
                let info = self.func.values.get(dst.index())?;
                if info.is_implied() {
                    return None;
                }
                let ret_idx = info
                    .source
                    .and_then(|vn| self.abi.int_ret_index(self.isa, vn));
                let is_ret_reg = ret_idx == Some(0)
                    || (ret_idx == Some(1)
                        && self.is_pair_return_ty(&self.proto.ret_ty, self.proto.ret_type_id));
                if ret_idx == Some(0) {
                    self.last_ret_val = Some(*dst);
                } else if ret_idx == Some(1) {
                    self.last_ret_hi_val = Some(*dst);
                }
                let uses = self.use_counts.get(dst).copied().unwrap_or(0);
                if uses == 0 && !(is_ret_reg && self.has_empty_return) {
                    return None;
                }
                let dst_name = self.value_names.get(dst)?.clone();
                let (dty, dtid) = self.value_ty(*dst);
                let rhs = self.lower_load_rhs(*addr, *size, &dty, origin);
                Some(AstStmt::new(
                    AstStmtKind::Assign {
                        lhs: AstExpr::var(dst_name, dty, origin).with_type_id(dtid),
                        rhs,
                    },
                    origin,
                ))
            }
            EffectOp::Store {
                addr, val, size, ..
            } => {
                // Skip raw prologue saves of suppressed callee-saved registers (e.g. `push rbp`,
                // `push {r4-r11, lr}`, `sd s0, ...`) and x86 `call` return-address pushes.
                if crate::lower_ast::expr_is_stack_based_with_defs(
                    self.func,
                    *addr,
                    Some(&self.assign_defs),
                ) && (crate::lower_ast::is_expr_suppressed_with_defs(
                    self.func,
                    *val,
                    &self.suppressed_values,
                    Some(&self.assign_defs),
                    0,
                ) || self.is_call_return_addr_push(*val, origin))
                {
                    return None;
                }
                let rhs = self.lower_expr(*val, origin, 0, &mut BTreeSet::new());
                let lhs = self.lower_mem_lvalue(*addr, *size, &rhs.ty, origin);
                let rhs = coerce_float_assign(rhs, &lhs.ty, origin);
                Some(AstStmt::new(AstStmtKind::Assign { lhs, rhs }, origin))
            }
            EffectOp::Call {
                target, args, rets, ..
            } => Some(self.lower_call(target, args, rets, origin)),
            EffectOp::CallOther {
                user_op, args, dst, ..
            } => {
                let op_name = self
                    .isa
                    .info()
                    .user_op_name(*user_op)
                    .map_or_else(|| format!("userop_{}", user_op.0), |s| s.to_string());
                // Skip benign architectural hint userops like `LOCK`/`UNLOCK`/`endbr`.
                if matches!(
                    crate::stdlib_archive::classify_user_op(&op_name),
                    crate::stdlib_archive::UserOpSemantic::BenignHint
                ) {
                    return None;
                }
                // Lower constant-immediate SSE/AVX lane shuffles directly to pure bit ops.
                if let Some(d) = dst
                    && matches!(
                        op_name.as_str(),
                        "pshuflw" | "vpshuflw" | "pshufhw" | "vpshufhw" | "pshufd" | "vpshufd"
                    )
                    && let Some((src_id, imm_id)) = match args.as_slice() {
                        [_, s, i] | [s, i] => Some((*s, *i)),
                        _ => None,
                    }
                    && let Some(PureExpr::Const { value: imm, .. }) =
                        self.func.exprs.get(imm_id.index())
                    && self.use_counts.get(d).copied().unwrap_or(0) > 0
                    && let Some(name) = self.value_names.get(d).cloned()
                {
                    let src_expr = self.lower_expr(src_id, origin, 0, &mut BTreeSet::new());
                    if let Some(shuf) = lower_sse_shuffle(&op_name, src_expr, *imm as u8, origin) {
                        let (ty, _) = self.value_ty(*d);
                        return Some(AstStmt::new(
                            AstStmtKind::Assign {
                                lhs: AstExpr::var(name, ty.clone(), origin),
                                rhs: AstExpr::new(
                                    AstExprKind::Cast {
                                        target: ty.clone(),
                                        expr: Box::new(shuf),
                                    },
                                    ty,
                                    origin,
                                ),
                            },
                            origin,
                        ));
                    }
                }
                // Lower ARM VFP scalar int-to-float userops (`vcvt.f64.s32` / `vcvt.f32.s32` /
                // unsigned variants) directly to standard typed casts.
                if let Some(d) = dst
                    && matches!(
                        self.view.arch(),
                        gndli_core::ArchId::Arm | gndli_core::ArchId::Thumb
                    )
                    && matches!(
                        op_name.as_str(),
                        "VectorSignedToFloat" | "VectorUnsignedToFloat"
                    )
                    && args.len() == 2
                    && let Some(&src_id) = args.first()
                    && self.func.expr_bits(src_id) == Some(32)
                    && self
                        .func
                        .values
                        .get(d.index())
                        .is_some_and(|i| i.bits == 32 || i.bits == 64)
                    && self.use_counts.get(d).copied().unwrap_or(0) > 0
                    && let Some(name) = self.value_names.get(d).cloned()
                {
                    let sb = self.func.expr_bits(src_id).unwrap_or(32);
                    let db = self.func.values[d.index()].bits;
                    let signed = op_name == "VectorSignedToFloat";
                    let src_e = float_to_int_bits(
                        self.lower_expr(src_id, origin, 0, &mut BTreeSet::new()),
                        origin,
                    );
                    let int_ty = AstType::Int { bits: sb, signed };
                    let int_e = AstExpr::new(
                        AstExprKind::Cast {
                            target: int_ty.clone(),
                            expr: Box::new(src_e),
                        },
                        int_ty,
                        origin,
                    );
                    let flt_ty = AstType::Float { bits: db };
                    let flt_e = AstExpr::new(
                        AstExprKind::Cast {
                            target: flt_ty.clone(),
                            expr: Box::new(int_e),
                        },
                        flt_ty,
                        origin,
                    );
                    let (dty, _) = self.value_ty(*d);
                    let rhs = coerce_float_assign(flt_e, &dty, origin);
                    return Some(AstStmt::new(
                        AstStmtKind::Assign {
                            lhs: AstExpr::var(name, dty, origin),
                            rhs,
                        },
                        origin,
                    ));
                }
                let ast_args: Vec<AstExpr> = args
                    .iter()
                    .map(|&a| self.lower_expr(a, origin, 0, &mut BTreeSet::new()))
                    .collect();
                let clean_op = sanitize_c_ident(&op_name, &format!("uop_{}", user_op.0));
                let intr_name = format!("intrinsic_{clean_op}");
                if let Some(d) = dst
                    && self.use_counts.get(d).copied().unwrap_or(0) > 0
                    && let Some(name) = self.value_names.get(d).cloned()
                {
                    let (ty, _) = self.value_ty(*d);
                    let call = crate::lower_expr::make_builtin_call(
                        &intr_name,
                        ast_args,
                        ty.clone(),
                        origin,
                    );
                    return Some(AstStmt::new(
                        AstStmtKind::Assign {
                            lhs: AstExpr::var(name, ty, origin),
                            rhs: call,
                        },
                        origin,
                    ));
                }
                let call = crate::lower_expr::make_builtin_call(
                    &intr_name,
                    ast_args,
                    AstType::Void,
                    origin,
                );
                Some(AstStmt::new(AstStmtKind::Expr(call), origin))
            }
        }
    }

    pub(crate) fn lower_load_slot_rhs(
        &self,
        slot: gndli_ir::SlotId,
        dty: &AstType,
        origin: Option<Address>,
    ) -> Option<AstExpr> {
        let slot_name = self.slot_names.get(&slot)?.clone();
        let sty = self
            .local_decls
            .get(&slot_name)
            .map_or_else(|| dty.clone(), |v| v.ty.clone());
        Some(AstExpr::var(slot_name, sty, origin))
    }

    pub(crate) fn lower_load_rhs(
        &self,
        addr: ExprId,
        size: u32,
        dty: &AstType,
        origin: Option<Address>,
    ) -> AstExpr {
        if size >= 4
            && let Some(got_addr) = self.const_address_of(addr)
            && let Some(sym_name) = resolve_got_func_symbol(self.view, got_addr)
        {
            let addr_expr = AstExpr::new(
                AstExprKind::Unary {
                    op: AstUnaryOp::AddrOf,
                    arg: Box::new(AstExpr::new(
                        AstExprKind::Global {
                            name: sym_name,
                            addr: got_addr,
                        },
                        AstType::Void,
                        origin,
                    )),
                },
                AstType::ptr(AstType::Void),
                origin,
            );
            return AstExpr::new(
                AstExprKind::Cast {
                    target: dty.clone(),
                    expr: Box::new(addr_expr),
                },
                dty.clone(),
                origin,
            );
        }
        self.lower_mem_lvalue(addr, size, dty, origin)
    }

    fn lower_mem_lvalue(
        &self,
        addr_id: ExprId,
        size: u32,
        hint_ty: &AstType,
        origin: Option<Address>,
    ) -> AstExpr {
        let access_bits = (size.clamp(1, 16) * 8) as u16;
        let elem_ty = if hint_ty.bit_width() == access_bits && *hint_ty != AstType::Void {
            hint_ty.clone()
        } else {
            AstType::uint(access_bits)
        };

        // Peel `Implied` SSA wrappers to expose `FieldAccess` / `PtrAdd` / `AddrOf` directly.
        let mut peeled_addr = addr_id;
        for _ in 0..4 {
            if let Some(PureExpr::Value(v)) = self.func.exprs.get(peeled_addr.index())
                && self
                    .func
                    .values
                    .get(v.index())
                    .is_some_and(|i| i.is_implied())
                && let Some(&(def, _)) = self.assign_defs.get(v)
            {
                peeled_addr = def;
            } else {
                break;
            }
        }
        if let Some(expr) = self.func.exprs.get(peeled_addr.index()) {
            match expr {
                PureExpr::FieldAccess {
                    base,
                    struct_ty,
                    field_offset,
                    field_name,
                    ..
                } => {
                    let b = self.lower_expr(*base, origin, 0, &mut BTreeSet::new());
                    let store = self.view.types();
                    if let Some((chain, fty)) =
                        find_nested_struct_field(store, *struct_ty, *field_offset, size, 0)
                    {
                        let mut cur = ensure_struct_ptr_base(b, store, *struct_ty, origin);
                        for (i, fname) in chain.iter().enumerate() {
                            let is_last = i + 1 == chain.len();
                            let step_ty = if is_last {
                                if fty == AstType::Void {
                                    elem_ty.clone()
                                } else {
                                    fty.clone()
                                }
                            } else {
                                AstType::Void
                            };
                            cur = make_member_expr(cur, fname.clone(), i == 0, step_ty, origin);
                        }
                        return cur;
                    }
                    let cur = ensure_struct_ptr_base(b, store, *struct_ty, origin);
                    return make_member_expr(cur, field_name.clone(), true, elem_ty, origin);
                }
                PureExpr::PtrAdd {
                    base,
                    index,
                    stride,
                    ..
                } if *stride > 0 && *stride as u32 == size => {
                    let b = self.lower_expr(*base, origin, 0, &mut BTreeSet::new());
                    let already_typed = matches!(
                        &b.ty,
                        AstType::Ptr { pointee, .. } | AstType::Array { elem: pointee, .. }
                            if pointee.as_ref() == &elem_ty
                                || (size == 1 && matches!(pointee.as_ref(), AstType::Int { bits: 8, .. }))
                    ) || (size == 1
                        && matches!(&b.ty, AstType::Named { name, .. } if name == "const char *" || name == "char *"));
                    let typed_base = if already_typed {
                        b
                    } else {
                        AstExpr::new(
                            AstExprKind::Cast {
                                target: AstType::ptr(elem_ty.clone()),
                                expr: Box::new(b),
                            },
                            AstType::ptr(elem_ty.clone()),
                            origin,
                        )
                    };
                    let idx = self.lower_expr(*index, origin, 0, &mut BTreeSet::new());
                    return AstExpr::new(
                        AstExprKind::Index {
                            base: Box::new(typed_base),
                            index: Box::new(idx),
                        },
                        elem_ty,
                        origin,
                    );
                }
                PureExpr::AddrOf { slot, .. } => {
                    if let Some(name) = self.slot_names.get(slot) {
                        return AstExpr::var(name.clone(), elem_ty, origin);
                    }
                }
                PureExpr::GlobalAddr { bits, addr } => {
                    if let Some(sym) = self.view.symbols_at(*addr).into_iter().find(|s| {
                        !s.name.is_empty() && !s.name.starts_with('.') && !is_mapping_symbol(s)
                    }) {
                        let base_name = sym.name.split('@').next().unwrap_or(&sym.name);
                        let clean = sanitize_c_ident(base_name, &format!("g_{:x}", addr.offset));
                        return AstExpr::new(
                            AstExprKind::Global {
                                name: clean,
                                addr: *addr,
                            },
                            elem_ty,
                            origin,
                        );
                    }
                    // Multi-byte reads of unnamed `.rodata` (e.g. `42` = `0x2a 00 00 00`) must not
                    // be misread as 1-byte NUL-terminated string literals (`*(uint32_t *)"*"`).
                    if size > 1 {
                        let raw = AstExpr::int_lit(u128::from(addr.offset), *bits, false, origin);
                        return AstExpr::new(
                            AstExprKind::Unary {
                                op: AstUnaryOp::Deref,
                                arg: Box::new(AstExpr::new(
                                    AstExprKind::Cast {
                                        target: AstType::ptr(elem_ty.clone()),
                                        expr: Box::new(raw),
                                    },
                                    AstType::ptr(elem_ty.clone()),
                                    origin,
                                )),
                            },
                            elem_ty,
                            origin,
                        );
                    }
                }
                _ => {}
            }
        }

        let ptr_expr = self.lower_expr(addr_id, origin, 0, &mut BTreeSet::new());
        if let Some(stack_mem) = crate::lower_fields::try_recover_stack_dwarf_access(
            &ptr_expr,
            self.sp_frame_base,
            &self.dwarf_locals,
            self.view.types(),
            size,
            &elem_ty,
            origin,
        ) {
            return stack_mem;
        }
        if let Some(sarr) = crate::lower_narrow::try_recover_struct_array_field(
            &ptr_expr,
            self.view.types(),
            size,
            &elem_ty,
            origin,
        ) {
            return sarr;
        }
        // If `addr_id` is `base + const_off` (or `base` with offset 0) and `view.types()` has a
        // matching struct field (either on `base`'s typed struct or as a unique non-zero-offset
        // field match for `size`), recover `((struct S *)base)->field`.
        if let Some(member) = self.try_recover_struct_member(addr_id, size, &elem_ty, origin) {
            return member;
        }
        if let Some(indexed) =
            crate::lower_fields::try_fold_scaled_index_lvalue(&ptr_expr, size, &elem_ty, origin)
        {
            return indexed;
        }
        let needs_cast =
            !matches!(&ptr_expr.ty, AstType::Ptr { pointee, .. } if pointee.as_ref() == &elem_ty);
        let typed_ptr = if needs_cast {
            AstExpr::new(
                AstExprKind::Cast {
                    target: AstType::ptr(elem_ty.clone()),
                    expr: Box::new(ptr_expr),
                },
                AstType::ptr(elem_ty.clone()),
                origin,
            )
        } else {
            ptr_expr
        };
        AstExpr::new(
            AstExprKind::Unary {
                op: AstUnaryOp::Deref,
                arg: Box::new(typed_ptr),
            },
            elem_ty,
            origin,
        )
    }

    fn lower_call(
        &mut self,
        target: &CallTarget,
        args: &[ExprId],
        rets: &[ValueId],
        origin: Option<Address>,
    ) -> AstStmt {
        let (callee_expr, raw_name, target_addr) = match target {
            CallTarget::Direct(addr) => {
                let raw = self
                    .view
                    .function_at(*addr)
                    .filter(|f| !is_mapping_symbol_name(&f.name))
                    .map(|f| f.name.clone())
                    .or_else(|| {
                        self.view
                            .symbols_at(*addr)
                            .into_iter()
                            .find(|s| !s.name.is_empty() && !is_mapping_symbol(s))
                            .map(|s| s.name.clone())
                    })
                    .or_else(|| resolve_plt_symbol_name(self.view, self.isa, *addr))
                    .unwrap_or_else(|| format!("sub_{:x}", addr.offset));
                let clean = sanitize_c_ident(
                    raw.split('@').next().unwrap_or(&raw),
                    &format!("sub_{:x}", addr.offset),
                );
                let ce = AstExpr::new(
                    AstExprKind::Global {
                        name: clean,
                        addr: *addr,
                    },
                    AstType::Void,
                    origin,
                );
                (ce, Some(raw), Some(*addr))
            }
            CallTarget::Indirect(e) => {
                let mut ce = self.lower_expr(*e, origin, 0, &mut BTreeSet::new());
                // ARM32/Thumb-2 `blx rN` and RISC-V `jalr`/`c.jalr` lift to `CALLIND(rN & ~1)`.
                // Strip the hardware LSB alignment mask so indirect call targets stay clean and
                // do not truncate/distort recompiled function-pointer calls.
                if matches!(
                    self.view.arch(),
                    gndli_core::ArchId::Arm
                        | gndli_core::ArchId::Thumb
                        | gndli_core::ArchId::Riscv32
                        | gndli_core::ArchId::Riscv64
                ) && let AstExprKind::Binary {
                    op: crate::ast::AstBinaryOp::BitAnd,
                    lhs,
                    rhs,
                } = &ce.kind
                    && let AstExprKind::IntLit(m) = rhs.kind
                    && (m == 0xffff_fffe || m == u128::from(u64::MAX - 1))
                {
                    ce = (**lhs).clone();
                }
                (ce, None, None)
            }
        };

        let callee_proto = if target_addr == Some(self.func.entry_addr) {
            Some(self.proto.clone())
        } else {
            target_addr
                .and_then(|a| self.known_protos.get(&a).cloned())
                .or_else(|| {
                    raw_name
                        .as_deref()
                        .and_then(|n| resolve_known_proto(self.view, target_addr, n, self.abi))
                })
                .or_else(|| {
                    raw_name.as_deref().and_then(|n| {
                        crate::calls_fmt::resolve_sret_proto(self.view, target_addr, n, self.abi)
                    })
                })
        };

        // Lower argument expressions.
        let mut ast_args: Vec<AstExpr> = args
            .iter()
            .map(|&a| self.lower_expr(a, origin, 0, &mut BTreeSet::new()))
            .collect();

        // Variadic format-string argument recovery & trimming (separating GP vs FP ABI banks and
        // placing typed placeholders for stack-spilled arguments resolved before `polish_ast`).
        let mut recovered_var_tys: Option<(usize, Vec<AstType>)> = None;
        if let Some(ref name) = raw_name
            && let Some(fmt_idx) = variadic_fmt_arg_index(name)
            && let Some(&fmt_expr) = args.get(fmt_idx)
            && let Some(fmt_addr) = self.const_address_of(fmt_expr)
            && let Some(var_tys) =
                recover_variadic_args(self.view, name, fmt_addr, self.abi.ptr_bits)
        {
            let is_flt =
                crate::lower_fields::classify_float_call_args(self.func, self.isa, self.abi, args);
            let is_arm = matches!(
                self.view.arch(),
                gndli_core::ArchId::Arm | gndli_core::ArchId::Thumb
            );
            let separate_fp = !self.abi.float_arg_regs.is_empty() && !is_arm;
            let fixed_end = (fmt_idx + 1).min(ast_args.len());
            ast_args = crate::export_stack_args::build_variadic_call_args(
                &crate::export_stack_args::VariadicCallSpec {
                    fixed_args: &ast_args[..fixed_end],
                    var_tys: &var_tys,
                    all_raw_args: &ast_args,
                    is_float_arg: &is_flt,
                    max_gp: self.abi.int_arg_regs.len(),
                    max_fp: self.abi.float_arg_regs.len(),
                    separate_fp_bank: separate_fp,
                    ptr_bits: self.abi.ptr_bits,
                    align_64_pairs: self.abi.ptr_bits == 32 && is_arm,
                    is_little_endian: self.view.endian() == gndli_core::Endianness::Little,
                    origin,
                },
            );
            recovered_var_tys = Some((fmt_idx, var_tys));
        } else if let Some(ref cp) = callee_proto
            && !cp.variadic
        {
            if cp.is_authoritative && !ast_args.is_empty() && ast_args.len() != cp.params.len() {
                self.arity_mismatch_count += 1;
            }
            if ast_args.len() > cp.params.len() {
                ast_args.truncate(cp.params.len());
            } else if ast_args.len() < cp.params.len() {
                // Keep call-site arity aligned with the callee prototype for valid C11 export
                // whenever upstream IR omitted an argument (mismatch already recorded if auth).
                self.arity_mismatch_count = self.arity_mismatch_count.saturating_add(1);
                for missing in &cp.params[ast_args.len()..] {
                    ast_args.push(default_ast_arg(&missing.ty, origin));
                }
            }
        }
        // Coerce fixed parameter pointer/integer mismatches for both variadic (e.g. `snprintf`)
        // and non-variadic calls so GCC 15 `-Wint-conversion` stays clean.
        if let Some(ref cp) = callee_proto {
            if ast_args.len() < cp.params.len() {
                for missing in &cp.params[ast_args.len()..] {
                    ast_args.push(default_ast_arg(&missing.ty, origin));
                }
            }
            for (arg, param) in ast_args.iter_mut().zip(cp.params.iter()) {
                if arg.ty != param.ty {
                    if matches!(param.ty, AstType::Float { .. })
                        != matches!(arg.ty, AstType::Float { .. })
                    {
                        let prev = arg.clone();
                        *arg = coerce_float_assign(prev, &param.ty, origin);
                    } else if arg.ty.is_ptr() || param.ty.is_ptr() {
                        let implicit_void = arg.ty.is_ptr()
                            && matches!(
                                &param.ty,
                                AstType::Ptr { pointee, is_const: true }
                                    if matches!(pointee.as_ref(), AstType::Void)
                            )
                            || (param.ty.is_void_ptr()
                                && matches!(
                                    &arg.ty,
                                    AstType::Ptr {
                                        is_const: false,
                                        ..
                                    }
                                ));
                        if !implicit_void {
                            let prev = arg.clone();
                            *arg = AstExpr::new(
                                AstExprKind::Cast {
                                    target: param.ty.clone(),
                                    expr: Box::new(prev),
                                },
                                param.ty.clone(),
                                origin,
                            );
                        }
                    } else if let AstExprKind::Cast {
                        target: AstType::Int { bits: 64, .. },
                        expr: inner,
                    } = &arg.kind
                        && param.ty.is_int_or_bool()
                        && param.ty.bit_width() <= 32
                        && inner.ty == param.ty
                    {
                        *arg = (**inner).clone();
                    }
                }
            }
        }
        // Coerce trailing variadic pointer and float/int bitcast arguments (e.g. `%s`, `%p`,
        // `%016llx` receiving a `double` variable holding raw IEEE-754 bits, or `%f` receiving
        // a `uint64_t` bit vector).
        if let Some((fmt_idx, var_tys)) = recovered_var_tys {
            for (offset, vty) in var_tys.iter().enumerate() {
                if let Some(arg) = ast_args.get_mut(fmt_idx + 1 + offset) {
                    if vty.is_ptr() && !arg.ty.is_ptr() {
                        let prev = float_to_int_bits(arg.clone(), origin);
                        *arg = AstExpr::new(
                            AstExprKind::Cast {
                                target: vty.clone(),
                                expr: Box::new(prev),
                            },
                            vty.clone(),
                            origin,
                        );
                    } else if vty.is_int_or_bool() && matches!(arg.ty, AstType::Float { .. }) {
                        *arg = float_to_int_bits(arg.clone(), origin);
                    } else if let AstType::Float { bits } = vty
                        && !matches!(arg.ty, AstType::Float { .. })
                    {
                        *arg = as_float_bits(arg.clone(), *bits, origin);
                    } else if vty.is_int_or_bool()
                        && vty.bit_width() <= 32
                        && let AstExprKind::Cast {
                            target: AstType::Int { bits: 64, .. },
                            expr: inner,
                        } = &arg.kind
                        && inner.ty.is_int_or_bool()
                        && inner.ty.bit_width() <= 32
                    {
                        *arg = (**inner).clone();
                    } else if vty.is_int_or_bool()
                        && vty.bit_width() == 64
                        && arg.ty.is_int_or_bool()
                        && arg.ty.bit_width() < 64
                    {
                        let prev = arg.clone();
                        *arg = AstExpr::new(
                            AstExprKind::Cast {
                                target: vty.clone(),
                                expr: Box::new(prev),
                            },
                            vty.clone(),
                            origin,
                        );
                    }
                }
            }
        }

        // For indirect calls without a resolved prototype, forward the leading integer-ABI
        // register arguments as `uintptr_t` (up to 6 GP args) and drop trailing 128-bit vector
        // scratch arguments that were appended after GP slots by `build_call_operands`.
        if target_addr.is_none() {
            let max_gp = self.abi.int_arg_regs.len().clamp(1, 6);
            let mut gp_args = Vec::new();
            for a in ast_args {
                if a.ty.bit_width() > 64 || matches!(a.ty, AstType::Float { .. }) {
                    break;
                }
                gp_args.push(a);
                if gp_args.len() >= max_gp {
                    break;
                }
            }
            ast_args = gp_args;
        }

        let ret_ty = callee_proto
            .as_ref()
            .map_or_else(|| AstType::uint(self.abi.ptr_bits), |p| p.ret_ty.clone());
        let call_expr = AstExpr::new(
            AstExprKind::Call {
                callee: Box::new(callee_expr),
                args: ast_args,
                target_addr,
            },
            ret_ty.clone(),
            origin,
        );

        // Any call clobbers caller-saved secondary return registers (e.g. `r1`/`edx`/`a1`);
        // clear before optionally recording a fresh 64-bit pair-return high half below.
        self.last_ret_hi_val = None;
        if ret_ty != AstType::Void
            && let Some(&ret_val) = rets.first()
            && self.use_counts.get(&ret_val).copied().unwrap_or(0) > 0
            && let Some(name) = self.value_names.get(&ret_val).cloned()
        {
            self.last_ret_val = Some(ret_val);
            let (dty, dtid) = self.value_ty(ret_val);
            let ret_rhs = crate::lower_narrow::rv64_sext_call_ret(
                call_expr,
                self.view.arch(),
                &ret_ty,
                &dty,
                origin,
            );
            let lo_assign = AstStmt::new(
                AstStmtKind::Assign {
                    lhs: AstExpr::var(name.clone(), dty.clone(), origin).with_type_id(dtid),
                    rhs: ret_rhs,
                },
                origin,
            );
            // On 32-bit ISAs (ARM/Thumb/x86/RV32), unpack the upper 32 bits of a 64-bit call
            // return into the secondary return register (`r1`/`edx`/`a1`) when used.
            if self.is_pair_return_ty(&ret_ty, None)
                && self.is_pair_return_ty(&dty, dtid)
                && let Some(&hi_val) = rets.get(1)
                && (self.use_counts.get(&hi_val).copied().unwrap_or(0) > 0
                    || (self.has_empty_return
                        && self.is_pair_return_ty(&self.proto.ret_ty, self.proto.ret_type_id)))
                && let Some(hi_name) = self.value_names.get(&hi_val).cloned()
                && hi_name != name
            {
                self.last_ret_hi_val = Some(hi_val);
                let (hty, htid) = self.value_ty(hi_val);
                let hi_assign = crate::lower_narrow::make_hi32_unpack_stmt(
                    name, dty, hi_name, hty, htid, origin,
                );
                return AstStmt::new(AstStmtKind::Block(vec![lo_assign, hi_assign]), origin);
            }
            return lo_assign;
        }
        AstStmt::new(AstStmtKind::Expr(call_expr), origin)
    }

    fn is_call_return_addr_push(&self, val: ExprId, origin: Option<Address>) -> bool {
        let Some(orig) = origin else {
            return false;
        };
        let Some(target) = self.const_address_of(val) else {
            return false;
        };
        if target.space != orig.space {
            return false;
        }
        let Some(delta) = target.offset.checked_sub(orig.offset) else {
            return false;
        };
        (1..=16).contains(&delta)
    }
}

#[cfg(test)]
pub(crate) use crate::lower_effects_field::is_pair_return_ast_ty;

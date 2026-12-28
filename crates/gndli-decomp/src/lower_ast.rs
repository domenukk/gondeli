//! Lowering of a structured [`Region`] tree plus `gndli_ir::MidFunc` into a typed
//! pre-emission [`AstFunc`].

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{FastMap, FastSet, new_fast_map, new_fast_set};

use gndli_core::{Address, BlockId, ProgramView, TypeId};
use gndli_ir::{
    BinaryOp, EffectOp, ExprId, HighVarId, InferredType, MidFunc, PureExpr, SlotId, Terminator,
    ValueId, ValueOrigin,
};
use gndli_sleigh::CompiledIsa;

use crate::ast::{
    AstBinaryOp, AstExpr, AstExprKind, AstFunc, AstStmt, AstStmtKind, AstSwitchArm, AstType,
    AstUnaryOp, AstVar, sanitize_c_ident,
};
use crate::calls::{AbiInfo, RecoveredProto};
use crate::export_types::type_id_to_ast;
use crate::mirror::{NodeId, Region};
use crate::mirror_ir::MirroredMidFunc;

/// Maximum recursion depth when lowering nested regions or inlined expressions.
pub(crate) const MAX_LOWER_DEPTH: usize = 256;

/// Convert a `gndli_ir::InferredType` into `(AstType, Option<TypeId>)`.
#[must_use]
pub fn inferred_type_to_ast(
    view: &ProgramView,
    ty: &InferredType,
    _ptr_bits: u16,
) -> (AstType, Option<TypeId>) {
    match ty {
        InferredType::Concrete(tid) => (type_id_to_ast(view.types(), *tid), Some(*tid)),
        InferredType::Void => (AstType::Void, None),
        InferredType::Bool => (AstType::Bool, None),
        InferredType::Uint(b) => (AstType::uint((*b).clamp(1, 128) as u16), None),
        InferredType::Sint(b) => (AstType::sint((*b).clamp(1, 128) as u16), None),
        InferredType::Int { bits, signed } => (
            AstType::Int {
                bits: (*bits).clamp(1, 128) as u16,
                signed: signed.unwrap_or(false),
            },
            None,
        ),
        InferredType::Float(b) => (
            AstType::Float {
                bits: (*b).clamp(16, 128) as u16,
            },
            None,
        ),
        InferredType::Unknown(b) => {
            let bits = (*b).clamp(1, 128) as u16;
            (AstType::uint(bits.max(1)), None)
        }
        InferredType::Ptr(inner) => {
            let (elem, _) = inferred_type_to_ast(view, inner, _ptr_bits);
            (AstType::ptr(elem), None)
        }
    }
}

/// Bundled inputs to [`lower_to_ast`].
pub struct LowerInput<'a> {
    /// Optimized Mid-IR function.
    pub func: &'a MidFunc,
    /// Cloned CFG mirror with discriminant mappings and synthetic phi-edge blocks.
    pub mirrored: &'a MirroredMidFunc,
    /// Structured region tree.
    pub region: &'a Region,
    /// Recovered prototype of the function being lowered.
    pub proto: &'a RecoveredProto,
    /// Previously recovered prototypes of callees in the program.
    pub known_protos: &'a BTreeMap<Address, RecoveredProto>,
    /// Immutable program database view.
    pub view: &'a ProgramView,
    /// Compiled ISA metadata.
    pub isa: &'a CompiledIsa,
    /// Resolved ABI register info.
    pub abi: &'a AbiInfo,
    /// Total lifted P-Code op count (for semantic-collapse detection).
    pub lifted_op_count: usize,
}

/// Lower `input` using an optional pre-indexed [`crate::display_ro::StructFieldIndex`].
pub(crate) fn lower_to_ast_with_index(
    input: LowerInput<'_>,
    struct_fields: Option<&crate::display_ro::StructFieldIndex>,
) -> AstFunc {
    let lifted_op_count = input.lifted_op_count;
    let region = input.region;
    let mut ctx = LowerCtx::new(input, struct_fields);
    let body = ctx.lower_region(region, 0);
    let arity_mismatch_count = ctx.arity_mismatch_count;
    let name = ctx.proto.name.clone();
    let original_name = ctx.func.name.clone();
    let entry = ctx.func.entry_addr;
    let ret_ty = ctx.proto.ret_ty.clone();
    let ret_type_id = ctx.proto.ret_type_id;
    let params = ctx.proto.params.clone();
    let variadic = ctx.proto.variadic;
    let calling_conv = Some(ctx.proto.calling_conv.clone());
    let locals = ctx.collect_locals(&body);

    AstFunc {
        name,
        original_name,
        entry,
        ret_ty,
        ret_type_id,
        params,
        variadic,
        locals,
        body,
        lifted_op_count,
        calling_conv,
        arity_mismatch_count,
    }
}

pub(crate) struct LowerCtx<'a> {
    pub(crate) func: &'a MidFunc,
    pub(crate) mirrored: &'a MirroredMidFunc,
    pub(crate) proto: &'a RecoveredProto,
    pub(crate) known_protos: &'a BTreeMap<Address, RecoveredProto>,
    pub(crate) view: &'a ProgramView,
    pub(crate) isa: &'a CompiledIsa,
    pub(crate) abi: &'a AbiInfo,
    pub(crate) assign_defs: BTreeMap<ValueId, (ExprId, Option<Address>)>,
    pub(crate) load_defs: FastMap<ValueId, (ExprId, u32, Option<Address>)>,
    pub(crate) load_slot_defs: FastMap<ValueId, (SlotId, Option<Address>)>,
    pub(crate) has_empty_return: bool,
    pub(crate) dwarf_locals: Vec<gndli_ir::DwarfLocalInfo>,
    pub(crate) use_counts: FastMap<ValueId, usize>,
    /// Stack slots used solely to spill/restore callee-saved registers.
    pub(crate) callee_saved_slots: FastSet<SlotId>,
    /// Values representing preserved live-in callee-saved registers or SP/FP/RA.
    pub(crate) suppressed_values: FastSet<ValueId>,
    /// Assigned C identifier per `ValueId` (sharing names across merged `HighVarId`s).
    pub(crate) value_names: FastMap<ValueId, String>,
    /// Assigned C identifier per `SlotId`.
    pub(crate) slot_names: FastMap<SlotId, String>,
    /// Local declarations keyed by variable name.
    pub(crate) local_decls: BTreeMap<String, AstVar>,
    /// Pre-computed phi edge copies `(pred_bb, succ_bb) -> [(dst_val, src_val)]`.
    pub(crate) phi_copies: FastMap<(BlockId, BlockId), Vec<(ValueId, ValueId)>>,
    /// Return-register tracking per block for fallback `Return([])` (low + high on 32-bit ISAs).
    pub(crate) last_ret_val: Option<ValueId>,
    pub(crate) last_ret_hi_val: Option<ValueId>,
    /// Counter for deterministic `var_N` generation.
    pub(crate) next_var_idx: u32,
    /// Byte offset inside `stack_frame[]` representing entry `SP` (for unpromoted/escaped
    /// stack-frame accesses).
    pub(crate) sp_frame_base: u64,
    /// Total byte size of `stack_frame[]` (`sp_frame_base + 128`).
    pub(crate) sp_frame_size: u64,
    /// Inferred concrete `struct` `TypeId` hints keyed by pointer base `HighVarId`/`ValueId`.
    pub(crate) struct_base_hints: BTreeMap<crate::lower_fields::BaseKey, TypeId>,
    /// Optional hoisted `(offset, size) -> unique struct field` index.
    pub(crate) struct_fields: Option<&'a crate::display_ro::StructFieldIndex>,
    /// Counter for caller/callee arity mismatches.
    pub(crate) arity_mismatch_count: u32,
}

impl<'a> LowerCtx<'a> {
    fn new(
        input: LowerInput<'a>,
        struct_fields: Option<&'a crate::display_ro::StructFieldIndex>,
    ) -> Self {
        let LowerInput {
            func,
            mirrored,
            proto,
            known_protos,
            view,
            isa,
            abi,
            ..
        } = input;
        let mut assign_defs = BTreeMap::new();
        let mut load_defs = new_fast_map();
        let mut load_slot_defs = new_fast_map();
        let mut use_counts: FastMap<ValueId, usize> = new_fast_map();
        let mut active_vals: FastSet<ValueId> = new_fast_set();
        let mut expr_stack: Vec<ExprId> = Vec::new();
        let mut seen_exprs: FastSet<ExprId> = new_fast_set();
        active_vals.extend(func.params.iter().copied());
        active_vals.extend(func.returns.iter().copied());
        for block in func.blocks.values() {
            for phi in &block.phis {
                active_vals.insert(phi.dst);
                for &(_, v) in &phi.incoming {
                    *use_counts.entry(v).or_insert(0) += 1;
                    active_vals.insert(v);
                }
            }
            for &eid in &block.effects {
                let idx = eid.index();
                let addr = func.origin_addrs.get(idx).copied().flatten();
                if let Some(eff) = func.effects.get(idx) {
                    match *eff {
                        EffectOp::Assign { dst, expr } => {
                            assign_defs.insert(dst, (expr, addr));
                        }
                        EffectOp::Load {
                            dst,
                            addr: laddr,
                            size,
                            volatile: false,
                            ..
                        } => {
                            load_defs.insert(dst, (laddr, size, addr));
                        }
                        EffectOp::LoadSlot { dst, slot, .. } => {
                            load_slot_defs.insert(dst, (slot, addr));
                        }
                        _ => {}
                    }
                    eff.for_each_def(|d| {
                        active_vals.insert(d);
                    });
                    eff.for_each_expr(|expr_id| {
                        count_expr_uses(func, expr_id, &mut use_counts);
                        collect_active_expr_vals(
                            func,
                            expr_id,
                            &mut expr_stack,
                            &mut seen_exprs,
                            &mut active_vals,
                        );
                    });
                }
            }
            block.term.for_each_expr(|expr_id| {
                count_expr_uses(func, expr_id, &mut use_counts);
                collect_active_expr_vals(
                    func,
                    expr_id,
                    &mut expr_stack,
                    &mut seen_exprs,
                    &mut active_vals,
                );
            });
        }
        let has_empty_return = func
            .blocks
            .values()
            .any(|b| matches!(&b.term, Terminator::Return(v) if v.is_empty()));
        let dwarf_locals = gndli_ir::parse_dwarf_locals(view, func.entry_addr);

        // Identify suppressed live-in callee-saved/SP/FP/RA values and spill slots.
        let mut suppressed_values = new_fast_set();
        for (idx, info) in func.values.iter().enumerate() {
            let vid = ValueId(idx as u32);
            if let ValueOrigin::LiveIn(vn) = info.origin
                && (abi.is_unaffected_varnode(isa, vn)
                    || Some(vn) == func.sp_reg
                    || Some(vn) == func.fp_reg)
            {
                suppressed_values.insert(vid);
            }
        }
        let callee_saved_slots = detect_callee_saved_slots(func, &suppressed_values);

        // Precompute phi edge copies.
        let mut phi_copies: FastMap<(BlockId, BlockId), Vec<(ValueId, ValueId)>> = new_fast_map();
        for (&succ_bb, block) in &func.blocks {
            for phi in &block.phis {
                for &(pred_bb, src_val) in &phi.incoming {
                    phi_copies
                        .entry((pred_bb, succ_bb))
                        .or_default()
                        .push((phi.dst, src_val));
                }
            }
        }

        let (sp_frame_base, sp_frame_size) = estimate_stack_frame_size(func);
        let struct_base_hints = crate::lower_fields::infer_struct_base_hints(
            func,
            view,
            isa,
            &assign_defs,
            struct_fields,
        );
        let mut ctx = Self {
            func,
            mirrored,
            proto,
            known_protos,
            view,
            isa,
            abi,
            assign_defs,
            load_defs,
            load_slot_defs,
            has_empty_return,
            dwarf_locals,
            use_counts,
            callee_saved_slots,
            suppressed_values,
            value_names: new_fast_map(),
            slot_names: new_fast_map(),
            local_decls: BTreeMap::new(),
            phi_copies,
            last_ret_val: None,
            last_ret_hi_val: None,
            next_var_idx: 1,
            sp_frame_base,
            sp_frame_size,
            struct_base_hints,
            struct_fields,
            arity_mismatch_count: 0,
        };
        ctx.assign_names(&active_vals);
        ctx
    }

    fn assign_names(&mut self, active_vals: &FastSet<ValueId>) {
        let mut occupied = gndli_core::new_fast_set();
        occupied.insert(self.proto.name.clone());
        for p in &self.proto.params {
            occupied.insert(p.name.clone());
        }

        // Reserve `stack_frame` byte array for functions with unpromoted/escaped stack accesses
        // (automatically pruned by `prune_unused_locals` when unreferenced).
        occupied.insert("stack_frame".to_string());
        self.local_decls.insert(
            "stack_frame".to_string(),
            AstVar {
                name: "stack_frame".to_string(),
                ty: AstType::Array {
                    elem: Box::new(AstType::uint(8)),
                    len: self.sp_frame_size,
                },
                type_id: None,
                stack_offset: None,
            },
        );

        let mut alloc_name = |hint: Option<&str>, next_idx: &mut u32| -> String {
            if let Some(h) = hint {
                let clean = sanitize_c_ident(h, "");
                if !clean.is_empty() && !is_noisy_abi_name(&clean) && occupied.insert(clean.clone())
                {
                    return clean;
                }
            }
            loop {
                let candidate = format!("var_{}", *next_idx);
                *next_idx += 1;
                if occupied.insert(candidate.clone()) {
                    return candidate;
                }
            }
        };

        // 1. Bind formal parameters to `proto.params`.
        let aarch64_sret = crate::calls_fmt::is_aarch64_sret_func(self.view, self.func.entry_addr)
            && self.proto.is_authoritative;
        let x8_vn = if aarch64_sret {
            self.isa.info().registers.varnode_by_name("x8")
        } else {
            None
        };
        let mut hv_names: FastMap<HighVarId, String> = new_fast_map();
        for (idx, &param_val) in self.func.params.iter().enumerate() {
            let p_idx = if aarch64_sret { idx + 1 } else { idx };
            if let Some(p) = self.proto.params.get(p_idx) {
                self.value_names.insert(param_val, p.name.clone());
                if let Some(hv) = self
                    .func
                    .values
                    .get(param_val.index())
                    .and_then(|i| i.high_var)
                {
                    hv_names.entry(hv).or_insert_with(|| p.name.clone());
                }
            }
        }
        // Also map live-in argument registers directly to `proto.params`.
        for (idx, info) in self.func.values.iter().enumerate() {
            let vid = ValueId(idx as u32);
            if self.value_names.contains_key(&vid) {
                continue;
            }
            let param_idx = match info.origin {
                ValueOrigin::Param(i) => Some(if aarch64_sret { i + 1 } else { i }),
                ValueOrigin::LiveIn(vn) if aarch64_sret && Some(vn) == x8_vn => Some(0),
                ValueOrigin::LiveIn(vn) => self
                    .abi
                    .int_arg_index(self.isa, vn)
                    .map(|i| if aarch64_sret { i + 1 } else { i }),
                _ => None,
            };
            if let Some(pi) = param_idx
                && let Some(p) = self.proto.params.get(pi)
            {
                self.value_names.insert(vid, p.name.clone());
                if let Some(hv) = info.high_var {
                    hv_names.entry(hv).or_insert_with(|| p.name.clone());
                }
            }
        }

        // 2. Name promoted stack slots (skipping callee-saved spill slots).
        for slot in &self.func.slots {
            if self.callee_saved_slots.contains(&slot.id) {
                continue;
            }
            let (raw_ty, type_id) = inferred_type_to_ast(self.view, &slot.ty, self.abi.ptr_bits);
            let ty = widen_to_storage_bits(raw_ty, (slot.size.clamp(1, 16) * 8) as u16);
            let name = alloc_name(slot.name_hint.as_deref(), &mut self.next_var_idx);
            self.slot_names.insert(slot.id, name.clone());
            self.local_decls.insert(
                name.clone(),
                AstVar {
                    name: name.clone(),
                    ty,
                    type_id,
                    stack_offset: Some(slot.stack_offset),
                },
            );
            if let Some(hv) = slot.high_var {
                hv_names.entry(hv).or_insert(name);
            }
        }

        // Collect HighVars actually returned by a `Terminator::Return(vals)` so `result` is
        // never assigned to unrelated pointer/scratch locals (especially in `void` functions).
        let mut returned_hvs: FastSet<HighVarId> = new_fast_set();
        if self.proto.ret_ty != AstType::Void {
            for blk in self.func.blocks.values() {
                if let Terminator::Return(vals) = &blk.term {
                    for &ve in vals {
                        if let Some(PureExpr::Value(v)) = self.func.exprs.get(ve.index())
                            && let Some(hv) =
                                self.func.values.get(v.index()).and_then(|i| i.high_var)
                        {
                            returned_hvs.insert(hv);
                        }
                    }
                }
            }
        }
        // 3. Name coalesced HighVars (filtering raw architectural register names and applying
        //    D3 struct-pointer & 32-bit sub-register width overrides).
        let hv_overrides = crate::lower_narrow::compute_hv_type_overrides(
            self.func,
            self.view,
            self.proto,
            self.abi.ptr_bits,
            &self.struct_base_hints,
        );
        for hv in &self.func.high_vars {
            if hv_names.contains_key(&hv.id) {
                continue;
            }
            let raw_hint = if hv.is_return && returned_hvs.contains(&hv.id) {
                Some("result")
            } else {
                hv.name_hint.as_deref()
            };
            let hint = raw_hint.filter(|h| {
                hv.slot.is_some()
                    || *h == "result"
                    || !crate::lower_narrow::is_raw_register_name(h, self.isa)
            });
            let name = alloc_name(hint, &mut self.next_var_idx);
            let (ty, type_id) = if let Some((oty, otid)) = hv_overrides.get(&hv.id) {
                (oty.clone(), *otid)
            } else {
                let (raw_ty, tid) = inferred_type_to_ast(self.view, &hv.ty, self.abi.ptr_bits);
                (widen_to_storage_bits(raw_ty, hv.bits), tid)
            };
            self.local_decls.insert(
                name.clone(),
                AstVar {
                    name: name.clone(),
                    ty,
                    type_id,
                    stack_offset: None,
                },
            );
            hv_names.insert(hv.id, name);
        }

        // 4. Bind remaining active SSA values (skip dead bump-arena entries left behind by DCE).
        for (idx, info) in self.func.values.iter().enumerate() {
            let vid = ValueId(idx as u32);
            if !active_vals.contains(&vid)
                || self.value_names.contains_key(&vid)
                || self.suppressed_values.contains(&vid)
            {
                continue;
            }
            if let Some(hv) = info.high_var
                && let Some(name) = hv_names.get(&hv)
            {
                self.value_names.insert(vid, name.clone());
                continue;
            }
            let (raw_ty, type_id) = inferred_type_to_ast(self.view, &info.ty, self.abi.ptr_bits);
            let ty = widen_to_storage_bits(raw_ty, info.bits);
            let hint = info
                .name_hint
                .as_deref()
                .filter(|h| !crate::lower_narrow::is_raw_register_name(h, self.isa));
            let name = alloc_name(hint, &mut self.next_var_idx);
            self.value_names.insert(vid, name.clone());
            self.local_decls.insert(
                name.clone(),
                AstVar {
                    name,
                    ty,
                    type_id,
                    stack_offset: None,
                },
            );
        }
    }

    fn collect_locals(self, body: &[AstStmt]) -> Vec<AstVar> {
        if !crate::display_ptr_opt::ast_within_depth(body) {
            return self.local_decls.into_values().collect();
        }
        let mut referenced = BTreeSet::new();
        for stmt in body {
            crate::ast_simplify::collect_stmt_all_vars(stmt, &mut referenced);
        }
        self.local_decls
            .into_values()
            .filter(|v| referenced.contains(&v.name))
            .collect()
    }

    pub(crate) fn value_ty(&self, vid: ValueId) -> (AstType, Option<TypeId>) {
        if let Some(name) = self.value_names.get(&vid) {
            if let Some(p) = self.proto.params.iter().find(|p| &p.name == name) {
                return (p.ty.clone(), p.type_id);
            }
            if let Some(l) = self.local_decls.get(name) {
                return (l.ty.clone(), l.type_id);
            }
        }
        match self.func.values.get(vid.index()) {
            Some(info) => inferred_type_to_ast(self.view, &info.ty, self.abi.ptr_bits),
            None => (AstType::uint(self.abi.ptr_bits), None),
        }
    }

    fn label_name(&self, nid: NodeId) -> String {
        if let Some(&bid) = self.mirrored.node_to_block.get(&nid)
            && let Some(blk) = self.func.block(bid)
        {
            return format!("lbl_{:x}", blk.origin_range.start);
        }
        format!("lbl_n{}", nid.0)
    }

    fn lower_region(&mut self, region: &Region, depth: usize) -> Vec<AstStmt> {
        if depth > MAX_LOWER_DEPTH {
            return vec![AstStmt::new(
                AstStmtKind::Comment("region depth limit reached".to_string()),
                Some(self.func.entry_addr),
            )];
        }
        match region {
            Region::Block { block_id, .. } => self.lower_block(*block_id),
            Region::Seq(items) => {
                let mut out = Vec::new();
                for item in items {
                    out.extend(self.lower_region(item, depth + 1));
                }
                out
            }
            Region::IfThen { cond, then_body } => {
                let c = self.lower_cond(cond, 0);
                let addr = c.origin_addr;
                let tb = self.lower_region(then_body, depth + 1);
                vec![AstStmt::new(
                    AstStmtKind::If {
                        cond: c,
                        then_body: tb,
                        else_body: None,
                    },
                    addr,
                )]
            }
            Region::IfElse {
                cond,
                then_body,
                else_body,
            } => {
                let c = self.lower_cond(cond, 0);
                let addr = c.origin_addr;
                let tb = self.lower_region(then_body, depth + 1);
                let eb = self.lower_region(else_body, depth + 1);
                vec![AstStmt::new(
                    AstStmtKind::If {
                        cond: c,
                        then_body: tb,
                        else_body: Some(eb),
                    },
                    addr,
                )]
            }
            Region::While { header, cond, body } => {
                let c = self.lower_cond(cond, 0);
                let addr = c.origin_addr;
                if let Some(h) = header {
                    let h_stmts = self.lower_region(h, depth + 1);
                    if h_stmts.is_empty() {
                        let b = self.lower_region(body, depth + 1);
                        vec![AstStmt::new(AstStmtKind::While { cond: c, body: b }, addr)]
                    } else {
                        let mut loop_body = h_stmts;
                        loop_body.push(AstStmt::new(
                            AstStmtKind::If {
                                cond: AstExpr::new(
                                    AstExprKind::Unary {
                                        op: AstUnaryOp::LogNot,
                                        arg: Box::new(c),
                                    },
                                    AstType::Bool,
                                    addr,
                                ),
                                then_body: vec![AstStmt::new(AstStmtKind::Break, addr)],
                                else_body: None,
                            },
                            addr,
                        ));
                        loop_body.extend(self.lower_region(body, depth + 1));
                        vec![AstStmt::new(
                            AstStmtKind::While {
                                cond: AstExpr::bool_lit(true, addr),
                                body: loop_body,
                            },
                            addr,
                        )]
                    }
                } else {
                    let b = self.lower_region(body, depth + 1);
                    vec![AstStmt::new(AstStmtKind::While { cond: c, body: b }, addr)]
                }
            }
            Region::DoWhile { body, cond } => {
                let b = self.lower_region(body, depth + 1);
                let c = self.lower_cond(cond, 0);
                let addr = c.origin_addr;
                vec![AstStmt::new(
                    AstStmtKind::DoWhile { body: b, cond: c },
                    addr,
                )]
            }
            Region::InfLoop { body } => {
                let b = self.lower_region(body, depth + 1);
                vec![AstStmt::new(
                    AstStmtKind::While {
                        cond: AstExpr::bool_lit(true, Some(self.func.entry_addr)),
                        body: b,
                    },
                    Some(self.func.entry_addr),
                )]
            }
            Region::For {
                init,
                cond,
                step,
                body,
            } => {
                let mut out = self.lower_region(init, depth + 1);
                let c = self.lower_cond(cond, 0);
                let addr = c.origin_addr;
                let mut b = self.lower_region(body, depth + 1);
                b.extend(self.lower_region(step, depth + 1));
                out.push(AstStmt::new(AstStmtKind::While { cond: c, body: b }, addr));
                out
            }
            Region::Switch {
                selector,
                var,
                arms,
                default,
            } => {
                let sel_expr = if let Some(vk) = var
                    && let Some(&eid) = self.mirrored.var_to_expr.get(vk)
                {
                    self.lower_expr(eid, None, 0, &mut BTreeSet::new())
                } else {
                    self.lower_expr(ExprId(selector.0), None, 0, &mut BTreeSet::new())
                };
                let addr = sel_expr.origin_addr;
                let ast_arms = arms
                    .iter()
                    .map(|arm| AstSwitchArm {
                        values: arm.values.clone(),
                        body: self.lower_region(&arm.body, depth + 1),
                        falls_through: arm.falls_through,
                    })
                    .collect();
                let ast_def = default.as_ref().map(|d| self.lower_region(d, depth + 1));
                vec![AstStmt::new(
                    AstStmtKind::Switch {
                        selector: sel_expr,
                        arms: ast_arms,
                        default: ast_def,
                    },
                    addr,
                )]
            }
            Region::ShortCircuitAnd { lhs, rhs } => {
                let e = AstExpr::new(
                    AstExprKind::Binary {
                        op: AstBinaryOp::LogAnd,
                        lhs: Box::new(self.lower_cond(lhs, 0)),
                        rhs: Box::new(self.lower_cond(rhs, 0)),
                    },
                    AstType::Bool,
                    None,
                );
                vec![AstStmt::new(AstStmtKind::Expr(e), None)]
            }
            Region::ShortCircuitOr { lhs, rhs } => {
                let e = AstExpr::new(
                    AstExprKind::Binary {
                        op: AstBinaryOp::LogOr,
                        lhs: Box::new(self.lower_cond(lhs, 0)),
                        rhs: Box::new(self.lower_cond(rhs, 0)),
                    },
                    AstType::Bool,
                    None,
                );
                vec![AstStmt::new(AstStmtKind::Expr(e), None)]
            }
            Region::Break => vec![AstStmt::new(AstStmtKind::Break, None)],
            Region::Continue => vec![AstStmt::new(AstStmtKind::Continue, None)],
            Region::Goto(nid) => vec![AstStmt::new(AstStmtKind::Goto(self.label_name(*nid)), None)],
            Region::Label(nid) => {
                vec![AstStmt::new(
                    AstStmtKind::Label(self.label_name(*nid)),
                    None,
                )]
            }
            Region::Return { block_id, addr } => vec![self.lower_return(*block_id, *addr)],
            Region::Indirect { target, addr } => {
                let t = self.lower_expr(ExprId(target.0), Some(*addr), 0, &mut BTreeSet::new());
                vec![AstStmt::new(
                    AstStmtKind::Comment(format!(
                        "unresolved indirect jump at {addr}: {}",
                        crate::print_c::format_c_expr(&t)
                    )),
                    Some(*addr),
                )]
            }
            Region::Trap { message, addr } => vec![AstStmt::new(
                AstStmtKind::Comment(format!("trap at {addr}: {message}")),
                Some(*addr),
            )],
        }
    }

    fn lower_block(&mut self, bid: BlockId) -> Vec<AstStmt> {
        if let Some(&(pred_bb, succ_bb)) = self.mirrored.phi_edge_blocks.get(&bid) {
            let mut out = Vec::new();
            if let Some(copies) = self.phi_copies.get(&(pred_bb, succ_bb)).cloned() {
                let addr = self
                    .func
                    .block(pred_bb)
                    .map_or(self.func.entry_addr, |b| b.origin_range.start_addr());
                self.emit_phi_copies(&copies, addr, &mut out);
            }
            return out;
        }
        let Some(block) = self.func.block(bid) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for &eid in &block.effects {
            if let Some(stmt) = self.lower_effect(eid, block) {
                if let AstStmtKind::Block(inner) = stmt.kind {
                    out.extend(inner);
                } else {
                    out.push(stmt);
                }
            }
        }
        // Emit SSA phi-node copies on unconditional jump edges (skipping self-copies).
        if let Terminator::Jump(succ_bb) = block.term
            && let Some(copies) = self.phi_copies.get(&(bid, succ_bb)).cloned()
        {
            self.emit_phi_copies(&copies, block.origin_range.start_addr(), &mut out);
        }
        out
    }

    fn emit_phi_copies(
        &mut self,
        copies: &[(ValueId, ValueId)],
        addr: Address,
        out: &mut Vec<AstStmt>,
    ) {
        let mut active: Vec<(String, String, AstType, AstType, ValueId)> = Vec::new();
        for &(dst, src) in copies {
            if self.suppressed_values.contains(&dst) {
                continue;
            }
            let Some(dst_name) = self.value_names.get(&dst).cloned() else {
                continue;
            };
            let src_name = self.value_names.get(&src).cloned().unwrap_or_default();
            let src_implied = self
                .func
                .values
                .get(src.index())
                .is_some_and(|s| s.is_implied());
            if dst_name == src_name && !src_implied {
                continue;
            }
            let (dty, _) = self.value_ty(dst);
            let (sty, _) = self.value_ty(src);
            if let Some(info) = self.func.values.get(dst.index())
                && let Some(ret_idx) = info
                    .source
                    .and_then(|vn| self.abi.int_ret_index(self.isa, vn))
            {
                if ret_idx == 0 {
                    self.last_ret_val = Some(dst);
                } else if ret_idx == 1 {
                    self.last_ret_hi_val = Some(dst);
                }
            }
            active.push((dst_name, src_name, dty, sty, src));
        }
        if active.is_empty() {
            return;
        }
        // Sequentialize safely (using temps only if a later copy reads an earlier LHS).
        let rhs_reads: gndli_core::FastSet<String> = active
            .iter()
            .filter(|(_, sn, _, _, _)| !sn.is_empty())
            .map(|(_, sn, _, _, _)| sn.clone())
            .collect();
        let mut remapped: gndli_core::FastMap<String, String> = gndli_core::new_fast_map();
        for (dst_name, src_name, dty, sty, src_val) in active {
            let rhs_expr = crate::lower_float::coerce_float_assign(
                if let Some(tmp) = remapped.get(&src_name) {
                    AstExpr::var(tmp.clone(), sty, Some(addr))
                } else {
                    self.lower_value(src_val, Some(addr), 0, &mut BTreeSet::new())
                },
                &dty,
                Some(addr),
            );
            if rhs_reads.contains(&dst_name) && !remapped.contains_key(&dst_name) {
                let tmp_name = format!("phi_tmp_{}", self.next_var_idx);
                self.next_var_idx += 1;
                self.local_decls.insert(
                    tmp_name.clone(),
                    AstVar {
                        name: tmp_name.clone(),
                        ty: dty.clone(),
                        type_id: None,
                        stack_offset: None,
                    },
                );
                out.push(AstStmt::new(
                    AstStmtKind::Assign {
                        lhs: AstExpr::var(tmp_name.clone(), dty.clone(), Some(addr)),
                        rhs: AstExpr::var(dst_name.clone(), dty.clone(), Some(addr)),
                    },
                    Some(addr),
                ));
                remapped.insert(dst_name.clone(), tmp_name);
            }
            out.push(AstStmt::new(
                AstStmtKind::Assign {
                    lhs: AstExpr::var(dst_name, dty, Some(addr)),
                    rhs: rhs_expr,
                },
                Some(addr),
            ));
        }
    }
}

fn widen_to_storage_bits(ty: AstType, storage_bits: u16) -> AstType {
    let min_bits = storage_bits.clamp(8, 128);
    match ty {
        AstType::Int { bits, signed } if bits < min_bits => AstType::Int {
            bits: min_bits,
            signed,
        },
        AstType::Unknown { bits } if bits < min_bits => AstType::uint(min_bits),
        AstType::Named { ref kind, .. } if kind == "struct" || kind == "union" => {
            AstType::uint(min_bits)
        }
        AstType::Array { .. } => AstType::uint(min_bits),
        other => other,
    }
}

fn estimate_stack_frame_size(func: &MidFunc) -> (u64, u64) {
    let mut max_depth = 256u64;
    for slot in &func.slots {
        if slot.stack_offset < 0 {
            let need = slot
                .stack_offset
                .unsigned_abs()
                .saturating_add(u64::from(slot.size));
            max_depth = max_depth.max(need);
        }
    }
    for expr in &func.exprs {
        if let PureExpr::PtrSub { offset, .. } = *expr
            && offset < 0
        {
            let mag = offset.unsigned_abs();
            if mag <= 65_536 {
                max_depth = max_depth.max(mag.saturating_add(64));
            }
        } else if let PureExpr::Binary {
            op: BinaryOp::Add,
            lhs,
            rhs,
            ..
        } = *expr
            && expr_is_stack_based(func, lhs)
            && let Some(PureExpr::Const { value, bits }) = func.exprs.get(rhs.index())
        {
            let signed = gndli_ir::sext_u128(*value, *bits);
            if (-65_536..0).contains(&signed) {
                max_depth = max_depth.max(signed.unsigned_abs() as u64 + 64);
            }
        }
    }
    // Round up to a 16-byte boundary and add 128 bytes of positive slack above entry SP.
    let base = max_depth.min(65_536).div_ceil(16) * 16;
    (base, base + 128)
}

fn is_noisy_abi_name(name: &str) -> bool {
    name.starts_with("in_")
        || name.starts_with("unaff_")
        || name.starts_with("extraout_")
        || name.starts_with("unique_")
        || name.starts_with("u_")
}

pub(crate) fn collect_active_expr_vals(
    func: &MidFunc,
    root: ExprId,
    stack: &mut Vec<ExprId>,
    seen: &mut FastSet<ExprId>,
    out: &mut FastSet<ValueId>,
) {
    stack.push(root);
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let Some(expr) = func.exprs.get(id.index()) else {
            continue;
        };
        if let PureExpr::Value(v) = *expr {
            out.insert(v);
        } else {
            expr.for_each_child(|c| stack.push(c));
        }
    }
}

fn count_expr_uses(func: &MidFunc, root: ExprId, counts: &mut FastMap<ValueId, usize>) {
    let mut stack = vec![root];
    let mut steps = 0usize;
    while let Some(id) = stack.pop() {
        steps += 1;
        if steps > 4_096 {
            break;
        }
        let Some(expr) = func.exprs.get(id.index()) else {
            continue;
        };
        if let PureExpr::Value(v) = *expr {
            *counts.entry(v).or_insert(0) += 1;
        } else {
            expr.for_each_child(|c| stack.push(c));
        }
    }
}

pub(crate) fn is_expr_suppressed(
    func: &MidFunc,
    root: ExprId,
    suppressed: &FastSet<ValueId>,
) -> bool {
    is_expr_suppressed_with_defs(func, root, suppressed, None, 0)
}

pub(crate) fn is_expr_suppressed_with_defs(
    func: &MidFunc,
    root: ExprId,
    suppressed: &FastSet<ValueId>,
    assign_defs: Option<&BTreeMap<ValueId, (ExprId, Option<Address>)>>,
    depth: usize,
) -> bool {
    if depth > 8 {
        return false;
    }
    match func.exprs.get(root.index()) {
        Some(PureExpr::Value(v)) => {
            if suppressed.contains(v) {
                return true;
            }
            if let Some(defs) = assign_defs
                && let Some(&(d, _)) = defs.get(v)
            {
                return is_expr_suppressed_with_defs(func, d, suppressed, assign_defs, depth + 1);
            }
            false
        }
        Some(PureExpr::Cast { src, .. } | PureExpr::Extract { src, .. }) => {
            is_expr_suppressed_with_defs(func, *src, suppressed, assign_defs, depth + 1)
        }
        _ => false,
    }
}

pub(crate) fn expr_is_stack_based(func: &MidFunc, root: ExprId) -> bool {
    expr_is_stack_based_with_defs(func, root, None)
}

pub(crate) fn expr_is_stack_based_with_defs(
    func: &MidFunc,
    root: ExprId,
    assign_defs: Option<&BTreeMap<ValueId, (ExprId, Option<Address>)>>,
) -> bool {
    let mut cur = root;
    for _ in 0..8 {
        match func.exprs.get(cur.index()) {
            Some(PureExpr::Value(v)) => {
                if func.values.get(v.index()).is_some_and(|i| {
                    i.source.is_some() && (i.source == func.sp_reg || i.source == func.fp_reg)
                }) {
                    return true;
                }
                if let Some(defs) = assign_defs
                    && let Some(&(d, _)) = defs.get(v)
                {
                    cur = d;
                    continue;
                }
                return false;
            }
            Some(PureExpr::AddrOf { .. }) => return true,
            Some(PureExpr::PtrSub { base, .. } | PureExpr::PtrAdd { base, .. }) => cur = *base,
            Some(PureExpr::Cast { src, .. }) => cur = *src,
            Some(PureExpr::Binary {
                op: BinaryOp::Add | BinaryOp::Sub,
                lhs,
                ..
            }) => cur = *lhs,
            _ => return false,
        }
    }
    false
}

/// Detect stack slots that are exclusively written with suppressed live-in callee-saved
/// registers (and never have their address taken).
fn detect_callee_saved_slots(func: &MidFunc, suppressed: &FastSet<ValueId>) -> FastSet<SlotId> {
    let mut has_saved_store = BTreeSet::new();
    let mut has_other_store = BTreeSet::new();
    let mut escaped = BTreeSet::new();
    for slot in &func.slots {
        if slot.escaped {
            escaped.insert(slot.id);
        }
    }
    for block in func.blocks.values() {
        for &eid in &block.effects {
            if let Some(EffectOp::StoreSlot { slot, val, .. }) = func.effects.get(eid.index()) {
                if is_expr_suppressed(func, *val, suppressed) {
                    has_saved_store.insert(*slot);
                } else {
                    has_other_store.insert(*slot);
                }
            }
        }
    }
    has_saved_store
        .into_iter()
        .filter(|s| !has_other_store.contains(s) && !escaped.contains(s))
        .collect()
}

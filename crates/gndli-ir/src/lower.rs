//! Lowering from `gndli-lift` [`LiftedFunction`] P-Code blocks into SSA [`MidFunc`].
//!
//! Expands intra-instruction `Branch`/`CBranch` transfers (both `Constant`-space relative offsets
//! and `inst_next`/`inst_start` code-space edges such as x86 `rep`/`cmovcc` and ARM `IT` skips)
//! into internal sub-blocks, normalizes overlapping sub-registers to canonical enclosing parents,
//! folds hardwired zero registers (`zero`, `XZR`, `WZR`), honors `.cspec` register roles, and
//! scales `Load`/`Store` addresses for spaces with `wordsize > 1`.

use std::collections::{BTreeMap, BTreeSet};

use gndli_core::{
    AddrRange, Address, BlockId, Endianness, FastMap, FastSet, ProgramView, TypeDef, Varnode,
    new_fast_map, new_fast_set,
};
use gndli_lift::{
    BasicBlock, BlockKey, CfgEdgeKind, LiftedFunction, LiftedInst, is_trap_userop,
    map_target_address, normalize_arm_interwork,
};
use gndli_sleigh::{
    CallingConvSpec, CompiledIsa, CompilerSpec, DecodedInst, IsaInfo, PcodeInst, PcodeOp, UserOpId,
};

use crate::error::IrError;
use crate::ir::{
    CallTarget, EffectOp, ExprId, IrDiagnosticKind, MemVer, MidBlock, MidFunc, PureExpr,
    Terminator, ValueId,
};
use crate::lower_util::{
    CcRole, canonical_reg, collect_cc_registers, has_mid_inst_next_cbranch, infer_fp_reg,
    infer_sp_fallback, inst_range, scan_register_usage, sign_extend_offset, vn_bits,
};
use crate::ssa;

/// Resolve a constant byte offset for a `register`-space `Load`/`Store`, following up to 4
/// same-block `Assign` temporaries (e.g. `unique` address materialization in SLEIGH).
fn resolve_local_const_offset(
    func: &MidFunc,
    mut expr: ExprId,
    effects: &[crate::ir::EffectId],
) -> Option<u64> {
    const MAX_HOPS: usize = 4;
    let mut limit = effects.len();
    for _ in 0..MAX_HOPS {
        match func.exprs.get(expr.index())? {
            PureExpr::Const { bits, value } => {
                if *bits == 0 || *bits > 128 {
                    return None;
                }
                let masked = *value & crate::ir::bit_mask(*bits);
                return (masked <= u128::from(u64::MAX)).then_some(masked as u64);
            }
            PureExpr::Value(v) => {
                // `lower.rs` runs pre-SSA and reuses `ValueId`s across writes; stop at the
                // nearest preceding effect defining `*v` (failing closed on non-`Assign` defs)
                // and restrict subsequent hops strictly to `effects[..def_idx]`.
                let mut found = None;
                for (idx, &eid) in effects[..limit].iter().enumerate().rev() {
                    let eff = &func.effects[eid.index()];
                    let mut defs_v = false;
                    eff.for_each_def(|d| {
                        if d == *v {
                            defs_v = true;
                        }
                    });
                    if defs_v {
                        if let EffectOp::Assign { dst, expr: rhs } = *eff
                            && dst == *v
                        {
                            found = Some((idx, rhs));
                        }
                        break;
                    }
                }
                let (def_idx, next) = found?;
                limit = def_idx;
                expr = next;
            }
            _ => return None,
        }
    }
    None
}

/// Pre-resolved indirect-jump switch descriptor injected before SSA construction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedSwitch {
    /// Entry address of the basic block containing the `BranchInd` terminator.
    pub ind_block_addr: Address,
    /// Register holding the jump-table index at entry of `ind_block_addr` (before the jump
    /// table load potentially overwrites it).
    pub selector_reg: Varnode,
    /// Bit width of the selector comparison (`8..=64`).
    pub selector_bits: u16,
    /// Deterministic mapping from case constant value to target basic-block address.
    pub cases: BTreeMap<u128, Address>,
    /// Default target basic-block address (typically the range-guard's out-of-bounds arm).
    pub default: Address,
}

/// Lower a [`LiftedFunction`] into a verified SSA [`MidFunc`].
pub fn lower_function(
    lifted: &LiftedFunction,
    isa: &CompiledIsa,
    view: &ProgramView,
) -> Result<MidFunc, IrError> {
    lower_function_with_info(lifted, isa.info(), isa.compiler_spec(), view)
}

/// Lower a [`LiftedFunction`] using explicit [`IsaInfo`] and optional [`CompilerSpec`].
pub fn lower_function_with_info(
    lifted: &LiftedFunction,
    info: &IsaInfo,
    cspec: Option<&CompilerSpec>,
    view: &ProgramView,
) -> Result<MidFunc, IrError> {
    lower_function_with_switches(lifted, info, cspec, view, &[])
}

/// Lower a [`LiftedFunction`] with pre-resolved jump-table switch descriptors applied prior to
/// SSA construction.
pub fn lower_function_with_switches(
    lifted: &LiftedFunction,
    info: &IsaInfo,
    cspec: Option<&CompilerSpec>,
    view: &ProgramView,
    switches: &[ResolvedSwitch],
) -> Result<MidFunc, IrError> {
    let mut ctx = LowerCtx::new(lifted, info, cspec, view);
    for sw in switches {
        ctx.switches.insert(sw.ind_block_addr, sw.clone());
    }
    ctx.lower_all()?;
    let mut func = ctx.func;
    ssa::construct_ssa(&mut func)?;
    Ok(func)
}

pub(crate) struct LowerCtx<'a> {
    pub(crate) lifted: &'a LiftedFunction,
    pub(crate) info: &'a IsaInfo,
    pub(crate) cspec: Option<&'a CompilerSpec>,
    pub(crate) view: &'a ProgramView,
    pub(crate) func: MidFunc,
    pub(crate) key_to_block: FastMap<BlockKey, BlockId>,
    pub(crate) addr_to_block: FastMap<Address, BlockId>,
    pub(crate) next_block_id: u64,
    pub(crate) reg_vars: FastMap<Varnode, ValueId>,
    pub(crate) unique_vars: FastMap<(usize, u64, u32), ValueId>,
    pub(crate) cur_unique_spans: Vec<(u64, u32)>,
    pub(crate) written_regs: FastSet<Varnode>,
    pub(crate) read_regs: FastSet<Varnode>,
    pub(crate) inst_seq: usize,
    pub(crate) switches: FastMap<Address, ResolvedSwitch>,
    pub(crate) pending_switch: Option<(ResolvedSwitch, ExprId)>,
}

impl<'a> LowerCtx<'a> {
    fn new(
        lifted: &'a LiftedFunction,
        info: &'a IsaInfo,
        cspec: Option<&'a CompilerSpec>,
        view: &'a ProgramView,
    ) -> Self {
        let name = view
            .function_at(lifted.entry)
            .map(|f| f.name.clone())
            .or_else(|| {
                view.symbols_at(lifted.entry)
                    .first()
                    .map(|s| s.name.clone())
            })
            .unwrap_or_else(|| format!("sub_{:x}", lifted.entry.offset));

        let mut key_to_block = new_fast_map();
        let mut addr_to_block = new_fast_map();
        let mut max_id = 0u64;
        for (key, bb) in &lifted.blocks {
            key_to_block.insert(*key, bb.id);
            addr_to_block.entry(key.0).or_insert(bb.id);
            max_id = max_id.max(bb.id.0);
        }
        let next_block_id = max_id.saturating_add(1);

        let entry_key = (lifted.entry, lifted.entry_context);
        let entry = key_to_block
            .get(&entry_key)
            .copied()
            .or_else(|| addr_to_block.get(&lifted.entry).copied())
            .unwrap_or(BlockId(0));

        let cc = cspec.and_then(|c| c.default_proto.as_ref());
        let sp_reg = info
            .sp_varnode()
            .or_else(|| {
                cspec
                    .and_then(|c| c.stack_pointer.as_ref())
                    .and_then(|sp| info.registers.varnode_by_name(&sp.register))
            })
            .or_else(|| infer_sp_fallback(info))
            .map(|vn| canonical_reg(info, vn));
        let fp_reg = infer_fp_reg(info).map(|vn| canonical_reg(info, vn));
        let extrapop = cc.and_then(|p| p.extrapop).unwrap_or(0);
        let stack_growth_positive = cspec
            .and_then(|c| c.stack_pointer.as_ref())
            .is_some_and(|sp| sp.growth_positive);

        let func = MidFunc {
            name,
            entry_addr: lifted.entry,
            addr_bits: (info.addr_bits.clamp(8, u32::from(u16::MAX))) as u16,
            big_endian: info.endian == Endianness::Big,
            entry,
            entry_mem: MemVer(0),
            mem_versions: 1,
            values: Vec::new(),
            exprs: Vec::new(),
            effects: Vec::new(),
            origin_addrs: Vec::new(),
            slots: Vec::new(),
            load_guards: Vec::new(),
            high_vars: Vec::new(),
            blocks: BTreeMap::new(),
            params: Vec::new(),
            returns: Vec::new(),
            diagnostics: Vec::new(),
            sp_reg,
            fp_reg,
            extrapop,
            stack_growth_positive,
            default_space: info.default_space,
            register_space: info.register_space,
            unique_space: info.unique_space,
            const_space: info.const_space,
        };

        let (written_regs, read_regs) = scan_register_usage(lifted, info);

        Self {
            lifted,
            info,
            cspec,
            view,
            func,
            key_to_block,
            addr_to_block,
            next_block_id,
            reg_vars: new_fast_map(),
            unique_vars: new_fast_map(),
            cur_unique_spans: Vec::new(),
            written_regs,
            read_regs,
            inst_seq: 0,
            switches: new_fast_map(),
            pending_switch: None,
        }
    }

    fn alloc_block_id(&mut self) -> BlockId {
        let id = BlockId(self.next_block_id);
        self.next_block_id = self.next_block_id.saturating_add(1);
        id
    }

    pub(crate) fn default_cc(&self) -> Option<&'a CallingConvSpec> {
        self.cspec.and_then(|c| c.default_proto.as_ref())
    }

    fn lower_all(&mut self) -> Result<(), IrError> {
        if self.lifted.blocks.is_empty()
            || !self.key_to_block.values().any(|&id| id == self.func.entry)
        {
            let empty_range = AddrRange {
                space: self.lifted.entry.space,
                start: self.lifted.entry.offset,
                end: self.lifted.entry.offset,
            };
            self.func.blocks.insert(
                self.func.entry,
                MidBlock {
                    id: self.func.entry,
                    phis: Vec::new(),
                    mem_phi: None,
                    effects: Vec::new(),
                    term: Terminator::Trap("empty lifted function".to_string()),
                    origin_range: empty_range,
                    is_internal: false,
                },
            );
            self.func.push_diag(
                IrDiagnosticKind::EmptyFunction,
                Some(self.lifted.entry),
                "lifted function contained no blocks for entry",
            );
            return Ok(());
        }

        // Seed formal parameter ValueIds from calling convention for registers actually read
        // (or declared by a known ProgramView FuncProto signature).
        self.seed_params();

        let keys: Vec<BlockKey> = self.lifted.blocks.keys().copied().collect();
        for key in keys {
            let bb = &self.lifted.blocks[&key];
            self.lower_basic_block(bb)?;
        }

        Ok(())
    }

    pub(crate) fn is_float_type(&self, tid: gndli_core::TypeId) -> bool {
        let resolved = match self.view.types().resolve_typedefs(tid) {
            Ok(r) => r,
            Err(_e) => tid,
        };
        matches!(self.view.get_type(resolved), Some(TypeDef::Float { .. }))
    }

    pub(crate) fn is_aggregate_type(&self, tid: gndli_core::TypeId) -> bool {
        let resolved = match self.view.types().resolve_typedefs(tid) {
            Ok(r) => r,
            Err(_e) => tid,
        };
        matches!(
            self.view.get_type(resolved),
            Some(
                TypeDef::Struct { .. }
                    | TypeDef::Union { .. }
                    | TypeDef::Array { .. }
                    | TypeDef::Opaque { .. }
            )
        )
    }

    fn seed_params(&mut self) {
        let proto_params: Option<Vec<gndli_core::TypeId>> = self
            .view
            .function_at(self.lifted.entry)
            .and_then(|f| f.signature)
            .and_then(|tid| self.view.types().resolve_typedefs(tid).ok()) // HYGIENE: missing/cyclic signature falls back to inferred params
            .and_then(|tid| self.view.get_type(tid))
            .and_then(|td| match td {
                TypeDef::FuncProto {
                    ret,
                    params,
                    variadic,
                    ..
                } if !*variadic
                    && !self.is_aggregate_type(*ret)
                    && params.iter().all(|p| !self.is_aggregate_type(p.ty)) =>
                {
                    Some(params.iter().map(|p| p.ty).collect())
                }
                _ => None,
            });
        let banks = collect_cc_registers(self.info, self.default_cc(), CcRole::Params);
        let mut seen: FastSet<Varnode> = new_fast_set();
        if let Some(param_tys) = proto_params {
            let (mut i_idx, mut f_idx) = (0usize, 0usize);
            for tid in param_tys {
                let slot = if self.is_float_type(tid) {
                    let s = banks.float.get(f_idx).copied();
                    f_idx += 1;
                    s
                } else {
                    let s = banks.int.get(i_idx).copied();
                    i_idx += 1;
                    s
                };
                if let Some(canon) = slot
                    && seen.insert(canon)
                {
                    let vid = self.get_or_create_reg_var(canon);
                    self.func.params.push(vid);
                }
            }
        } else {
            for canon in banks.int.into_iter().chain(banks.float) {
                if self.read_regs.contains(&canon) && seen.insert(canon) {
                    let vid = self.get_or_create_reg_var(canon);
                    self.func.params.push(vid);
                }
            }
        }
    }

    fn lower_basic_block(&mut self, bb: &BasicBlock) -> Result<(), IrError> {
        let mut cur_id = bb.id;
        let mut cur_effects: Vec<crate::ir::EffectId> = Vec::new();
        let mut cur_range = bb.range;
        let mut cur_is_internal = false;
        let last_inst_idx = bb.insts.len().saturating_sub(1);
        self.cur_unique_spans.clear();

        self.pending_switch = if let Some(sw) = self.switches.get(&bb.range.start_addr()).cloned() {
            let seq = self.inst_seq;
            let raw = self.read_varnode(
                seq,
                sw.selector_reg,
                Some(bb.range.start_addr()),
                &mut cur_effects,
            );
            let sel_expr =
                if self.func.expr_bits(raw).unwrap_or(sw.selector_bits) > sw.selector_bits {
                    self.func.alloc_expr(PureExpr::Cast {
                        bits: sw.selector_bits,
                        kind: crate::ir::CastKind::Trunc,
                        src: raw,
                    })
                } else {
                    raw
                };
            // Snapshot into a fresh synthetic variable at block entry so subsequent jump-table
            // address calculation inside `bb` (e.g. `movsxd rcx, [r8+rcx*4]`) cannot overwrite
            // the selector before `construct_ssa` renames `Terminator::Switch::val`.
            let snap = self.alloc_temp_var(sw.selector_bits);
            let snap_eid = self.func.alloc_effect(
                EffectOp::Assign {
                    dst: snap,
                    expr: sel_expr,
                },
                Some(bb.range.start_addr()),
            );
            cur_effects.push(snap_eid);
            let snap_expr = self.func.value_expr(snap);
            Some((sw, snap_expr))
        } else {
            None
        };

        let fallthrough_edge_target = bb.edges.iter().find_map(|e| {
            if matches!(
                e.kind,
                CfgEdgeKind::Fallthrough | CfgEdgeKind::CondFalse | CfgEdgeKind::CallFallthrough
            ) {
                self.resolve_edge_block(e.target?, e.target_context)
            } else {
                None
            }
        });
        let has_trap_edge = bb.edges.iter().any(|e| e.kind == CfgEdgeKind::Trap);

        for (i_idx, inst) in bb.insts.iter().enumerate() {
            let is_last = i_idx == last_inst_idx;
            let seq = self.inst_seq;
            self.inst_seq += 1;

            let decoded = &inst.decoded;
            let op_count = decoded.ops.len();
            if op_count == 0 {
                self.cur_unique_spans.clear();
                continue;
            }
            self.prepare_unique_spans(&decoded.ops);

            let inst_next_addr = decoded.addr.checked_add(u64::from(decoded.len));
            let allow_inst_start = has_mid_inst_next_cbranch(decoded, self.info.const_space);

            // Detect intra-instruction branches and compute sub-block leaders within 0..=op_count.
            let mut leaders: BTreeSet<usize> = BTreeSet::new();
            let _ins0 = leaders.insert(0);
            let mut has_intra_cf = false;
            for (op_idx, op) in decoded.ops.iter().enumerate() {
                if matches!(op.op, PcodeOp::Branch | PcodeOp::CBranch)
                    && let Some(&target) = op.inputs.first()
                    && let Some(resolved) = self.resolve_intra_target(
                        decoded,
                        op_idx,
                        target,
                        inst_next_addr,
                        allow_inst_start,
                    )
                {
                    has_intra_cf = true;
                    let _ins_t = leaders.insert(resolved);
                    if op_idx < op_count {
                        let _ins_n = leaders.insert(op_idx + 1);
                    }
                }
            }

            if !has_intra_cf {
                // Fast linear path: emit every op straight into `cur_effects`.
                for (op_idx, op) in decoded.ops.iter().enumerate() {
                    if let Some(term) = self.lower_op_into(
                        seq,
                        inst,
                        bb,
                        op,
                        op_idx,
                        None,
                        &mut cur_effects,
                        is_last,
                        fallthrough_edge_target,
                        has_trap_edge,
                    )? {
                        self.finish_block(cur_id, cur_effects, term, cur_range, cur_is_internal);
                        return Ok(());
                    }
                }
                continue;
            }

            // Instruction contains intra-instruction branches: split into deterministic sub-blocks.
            let _ins_exit = leaders.insert(op_count);
            let leader_list: Vec<usize> = leaders.into_iter().collect();
            let mut leader_to_block: FastMap<usize, BlockId> = new_fast_map();
            let needs_loop_split = leader_list.contains(&0)
                && decoded.ops.iter().enumerate().any(|(oi, op)| {
                    matches!(op.op, PcodeOp::Branch | PcodeOp::CBranch)
                        && op.inputs.first().is_some_and(|&t| {
                            self.resolve_intra_target(
                                decoded,
                                oi,
                                t,
                                inst_next_addr,
                                allow_inst_start,
                            ) == Some(0)
                        })
                });

            if needs_loop_split && !cur_effects.is_empty() {
                let loop_hdr = self.alloc_block_id();
                self.finish_block(
                    cur_id,
                    cur_effects,
                    Terminator::Jump(loop_hdr),
                    cur_range,
                    cur_is_internal,
                );
                cur_id = loop_hdr;
                cur_effects = Vec::new();
                cur_range = inst_range(decoded);
                cur_is_internal = true;
            }

            leader_to_block.insert(0, cur_id);
            for &ld in &leader_list[1..] {
                leader_to_block.insert(ld, self.alloc_block_id());
            }
            let exit_bb = leader_to_block[&op_count];
            let sub_range = inst_range(decoded);

            for win in leader_list.windows(2) {
                let start = win[0];
                let end = win[1];
                let sub_id = leader_to_block[&start];
                let (mut sub_effs, this_range, this_internal) = if start == 0 {
                    (std::mem::take(&mut cur_effects), cur_range, cur_is_internal)
                } else {
                    (Vec::new(), sub_range, true)
                };
                let mut term_opt = None;
                for (offset, op) in decoded.ops[start..end].iter().enumerate() {
                    let op_idx = start + offset;
                    if let Some(term) = self.lower_op_into(
                        seq,
                        inst,
                        bb,
                        op,
                        op_idx,
                        Some((&leader_to_block, inst_next_addr, allow_inst_start)),
                        &mut sub_effs,
                        is_last,
                        fallthrough_edge_target,
                        has_trap_edge,
                    )? {
                        term_opt = Some(term);
                        break;
                    }
                }
                let next_bb = leader_to_block[&end];
                let term = term_opt.unwrap_or(Terminator::Jump(next_bb));
                self.finish_block(sub_id, sub_effs, term, this_range, this_internal);
            }

            cur_id = exit_bb;
            cur_effects = Vec::new();
            cur_range = AddrRange {
                space: bb.range.space,
                start: decoded.fallthrough_addr().offset.min(bb.range.end),
                end: bb.range.end,
            };
            cur_is_internal = true;
        }

        // Block ended without an explicit terminating P-Code op (e.g., fallthrough or call block).
        let final_term = if let Some(ft) = fallthrough_edge_target {
            Terminator::Jump(ft)
        } else if has_trap_edge {
            Terminator::Trap("trap".to_string())
        } else if let Some(edge) = bb.edges.first() {
            match edge.kind {
                CfgEdgeKind::Return => self.make_return_terminator(),
                CfgEdgeKind::Branch | CfgEdgeKind::CondTrue => {
                    if let Some(target) = edge.target
                        && let Some(tid) = self.resolve_edge_block(target, edge.target_context)
                    {
                        Terminator::Jump(tid)
                    } else {
                        Terminator::Trap("unresolved external branch target".to_string())
                    }
                }
                CfgEdgeKind::Call => Terminator::Trap("noreturn call".to_string()),
                CfgEdgeKind::Indirect => {
                    let u = self.func.alloc_expr(PureExpr::Unknown {
                        bits: self.func.addr_bits,
                        reason: "indirect edge".to_string(),
                    });
                    Terminator::Indirect(u)
                }
                _ => Terminator::Trap("fallthrough outside function".to_string()),
            }
        } else {
            Terminator::Trap("block terminated without outgoing edge".to_string())
        };
        self.finish_block(cur_id, cur_effects, final_term, cur_range, cur_is_internal);
        Ok(())
    }

    fn finish_block(
        &mut self,
        id: BlockId,
        effects: Vec<crate::ir::EffectId>,
        term: Terminator,
        origin_range: AddrRange,
        is_internal: bool,
    ) {
        self.func.blocks.insert(
            id,
            MidBlock {
                id,
                phis: Vec::new(),
                mem_phi: None,
                effects,
                term,
                origin_range,
                is_internal,
            },
        );
    }

    #[allow(clippy::too_many_arguments)] // HYGIENE: internal instruction-lowering context avoids heap-allocating a wrapper struct per P-Code op
    fn lower_op_into(
        &mut self,
        seq: usize,
        inst: &LiftedInst,
        bb: &BasicBlock,
        op: &PcodeInst,
        op_idx: usize,
        intra: Option<(&FastMap<usize, BlockId>, Option<Address>, bool)>,
        effects: &mut Vec<crate::ir::EffectId>,
        is_last_inst: bool,
        fallthrough: Option<BlockId>,
        has_trap_edge: bool,
    ) -> Result<Option<Terminator>, IrError> {
        let origin = Some(inst.decoded.addr);
        match op.op {
            PcodeOp::Copy => {
                if let (Some(&out), Some(&inp)) = (op.output.as_ref(), op.inputs.first()) {
                    let val = self.read_varnode(seq, inp, origin, effects);
                    self.write_varnode(seq, out, val, origin, effects);
                }
            }
            PcodeOp::Load => {
                let (Some(&out), Some(&ptr_vn), Some(space)) =
                    (op.output.as_ref(), op.inputs.get(1), op.target_space)
                else {
                    self.func.push_diag(
                        IrDiagnosticKind::MalformedPcode,
                        origin,
                        "Load missing output, pointer, or target_space",
                    );
                    return Ok(None);
                };
                let raw_ptr = self.read_varnode(seq, ptr_vn, origin, effects);
                let addr_expr = self.scale_word_addr(space, raw_ptr);
                // Some SLEIGH specs (e.g. RISC-V `fmv.x.d`) emit `LOAD` from `register` space at a
                // constant offset; lower that directly as a register read instead of a RAM load.
                if space == self.info.register_space
                    && (1..=16).contains(&out.size)
                    && let Some(off) = resolve_local_const_offset(&self.func, addr_expr, effects)
                {
                    let reg_vn = Varnode {
                        space,
                        offset: off,
                        size: out.size,
                    };
                    let val = self.read_varnode(seq, reg_vn, origin, effects);
                    self.write_varnode(seq, out, val, origin, effects);
                    return Ok(None);
                }
                let bits = vn_bits(out);
                let tmp = self.alloc_temp_var(bits);
                let volatile = self.is_volatile_space(space);
                let eid = self.func.alloc_effect(
                    EffectOp::Load {
                        dst: tmp,
                        space,
                        addr: addr_expr,
                        size: out.size,
                        mem: MemVer(0),
                        volatile,
                    },
                    origin,
                );
                effects.push(eid);
                let expr = self.func.value_expr(tmp);
                self.write_varnode(seq, out, expr, origin, effects);
            }
            PcodeOp::Store => {
                let (Some(&ptr_vn), Some(&val_vn), Some(space)) =
                    (op.inputs.get(1), op.inputs.get(2), op.target_space)
                else {
                    self.func.push_diag(
                        IrDiagnosticKind::MalformedPcode,
                        origin,
                        "Store missing pointer, value, or target_space",
                    );
                    return Ok(None);
                };
                let raw_ptr = self.read_varnode(seq, ptr_vn, origin, effects);
                let addr_expr = self.scale_word_addr(space, raw_ptr);
                let val_expr = self.read_varnode(seq, val_vn, origin, effects);
                if space == self.info.register_space
                    && (1..=16).contains(&val_vn.size)
                    && let Some(off) = resolve_local_const_offset(&self.func, addr_expr, effects)
                {
                    let reg_vn = Varnode {
                        space,
                        offset: off,
                        size: val_vn.size,
                    };
                    self.write_varnode(seq, reg_vn, val_expr, origin, effects);
                    return Ok(None);
                }
                let volatile = self.is_volatile_space(space);
                let eid = self.func.alloc_effect(
                    EffectOp::Store {
                        out_mem: MemVer(0),
                        in_mem: MemVer(0),
                        space,
                        addr: addr_expr,
                        val: val_expr,
                        size: val_vn.size,
                        volatile,
                    },
                    origin,
                );
                effects.push(eid);
            }
            PcodeOp::Branch => {
                let Some(&target_vn) = op.inputs.first() else {
                    return Ok(Some(Terminator::Trap("Branch missing target".to_string())));
                };
                if let Some((leaders, inst_next, allow_start)) = intra
                    && let Some(resolved) = self.resolve_intra_target(
                        &inst.decoded,
                        op_idx,
                        target_vn,
                        inst_next,
                        allow_start,
                    )
                {
                    return Ok(Some(Terminator::Jump(leaders[&resolved])));
                }
                if target_vn.space == self.info.const_space {
                    // Self-relative branch to op_idx + 1 (already sequential) or out-of-range.
                    return Ok(Some(Terminator::Trap(
                        "unresolved relative Branch".to_string(),
                    )));
                }
                return Ok(Some(
                    self.resolve_external_branch(inst, bb, target_vn, effects, origin),
                ));
            }
            PcodeOp::CBranch => {
                let (Some(&target_vn), Some(&cond_vn)) = (op.inputs.first(), op.inputs.get(1))
                else {
                    return Ok(Some(Terminator::Trap(
                        "CBranch missing target or condition".to_string(),
                    )));
                };
                let cond_raw = self.read_varnode(seq, cond_vn, origin, effects);
                let cond = self.make_bool(cond_raw);
                let else_bb = if let Some((leaders, _, _)) = intra {
                    leaders.get(&(op_idx + 1)).copied()
                } else {
                    fallthrough
                };
                if let Some((leaders, inst_next, allow_start)) = intra
                    && let Some(resolved) = self.resolve_intra_target(
                        &inst.decoded,
                        op_idx,
                        target_vn,
                        inst_next,
                        allow_start,
                    )
                {
                    let then_bb = leaders[&resolved];
                    let else_id = else_bb.unwrap_or(then_bb);
                    return Ok(Some(Terminator::Branch {
                        cond,
                        then_bb,
                        else_bb: else_id,
                    }));
                }
                let then_term = self.resolve_external_branch(inst, bb, target_vn, effects, origin);
                let then_bb = match then_term {
                    Terminator::Jump(id) => id,
                    other => {
                        let stub = self.alloc_block_id();
                        self.finish_block(stub, Vec::new(), other, inst_range(&inst.decoded), true);
                        stub
                    }
                };
                let else_id = if let Some(eb) = else_bb {
                    eb
                } else {
                    let stub = self.alloc_block_id();
                    self.finish_block(
                        stub,
                        Vec::new(),
                        Terminator::Trap("missing CBranch fallthrough".to_string()),
                        inst_range(&inst.decoded),
                        true,
                    );
                    stub
                };
                return Ok(Some(Terminator::Branch {
                    cond,
                    then_bb,
                    else_bb: else_id,
                }));
            }
            PcodeOp::BranchInd => {
                if let Some((sw, sel_expr)) = self.pending_switch.take()
                    && let Some(default_bb) = self.resolve_edge_block(sw.default, None)
                {
                    let mut cases = BTreeMap::new();
                    for (k, taddr) in sw.cases {
                        if let Some(tbb) = self.resolve_edge_block(taddr, None) {
                            cases.insert(k, tbb);
                        }
                    }
                    if !cases.is_empty() {
                        return Ok(Some(Terminator::Switch {
                            val: sel_expr,
                            cases,
                            default: default_bb,
                        }));
                    }
                }
                let target_expr = match op.inputs.first() {
                    Some(&vn) => self.read_varnode(seq, vn, origin, effects),
                    None => self.func.alloc_expr(PureExpr::Unknown {
                        bits: self.func.addr_bits,
                        reason: "BranchInd missing target".to_string(),
                    }),
                };
                // Check ProgramView indirect edges for known targets.
                let resolved_edges: Vec<BlockId> = self
                    .view
                    .indirect_edges_from(inst.decoded.addr)
                    .into_iter()
                    .filter_map(|e| self.resolve_edge_block(e.to, None))
                    .collect();
                if resolved_edges.len() == 1 {
                    return Ok(Some(Terminator::Jump(resolved_edges[0])));
                }
                if crate::lower_call::is_got_tail_jump(
                    self,
                    inst.decoded.addr,
                    target_expr,
                    effects,
                ) {
                    return Ok(Some(self.emit_direct_tail_call(
                        inst.decoded.addr,
                        origin,
                        effects,
                    )));
                }
                self.func.push_diag(
                    IrDiagnosticKind::UnresolvedIndirect,
                    origin,
                    "unresolved indirect branch",
                );
                return Ok(Some(Terminator::Indirect(target_expr)));
            }
            PcodeOp::Call => {
                let target_addr = match op.inputs.first() {
                    Some(&vn) => {
                        map_target_address(self.info, self.view, inst.decoded.addr.space, vn)
                    }
                    None => {
                        self.func.push_diag(
                            IrDiagnosticKind::MalformedPcode,
                            origin,
                            "Call missing target",
                        );
                        return Ok(None);
                    }
                };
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
                self.emit_extrapop(origin, effects);
                if is_last_inst && op_idx + 1 == inst.decoded.ops.len() {
                    if let Some(ft) = fallthrough {
                        return Ok(Some(Terminator::Jump(ft)));
                    }
                    return Ok(Some(Terminator::Trap("noreturn call".to_string())));
                }
            }
            PcodeOp::CallInd => {
                let target_expr = match op.inputs.first() {
                    Some(&vn) => self.read_varnode(seq, vn, origin, effects),
                    None => self.func.alloc_expr(PureExpr::Unknown {
                        bits: self.func.addr_bits,
                        reason: "CallInd missing target".to_string(),
                    }),
                };
                let (args, rets) = self.build_call_operands(None);
                let eid = self.func.alloc_effect(
                    EffectOp::Call {
                        target: CallTarget::Indirect(target_expr),
                        args,
                        rets,
                        in_mem: MemVer(0),
                        out_mem: MemVer(0),
                    },
                    origin,
                );
                effects.push(eid);
                self.emit_extrapop(origin, effects);
                if is_last_inst && op_idx + 1 == inst.decoded.ops.len() {
                    if let Some(ft) = fallthrough {
                        return Ok(Some(Terminator::Jump(ft)));
                    }
                    return Ok(Some(Terminator::Trap("noreturn indirect call".to_string())));
                }
            }
            PcodeOp::CallOther => {
                let user_op = op
                    .user_op
                    .or_else(|| op.inputs.first().map(|v| UserOpId(v.offset as u32)))
                    .unwrap_or(UserOpId(0));
                let mut args = Vec::new();
                for &inp in op.inputs.iter().skip(1) {
                    args.push(self.read_varnode(seq, inp, origin, effects));
                }
                let (dst_tmp, out_vn) = match op.output {
                    Some(out) => (Some(self.alloc_temp_var(vn_bits(out))), Some(out)),
                    None => (None, None),
                };
                let eid = self.func.alloc_effect(
                    EffectOp::CallOther {
                        user_op,
                        args,
                        dst: dst_tmp,
                        in_mem: MemVer(0),
                        out_mem: MemVer(0),
                    },
                    origin,
                );
                effects.push(eid);
                if let (Some(tmp), Some(out)) = (dst_tmp, out_vn) {
                    let expr = self.func.value_expr(tmp);
                    self.write_varnode(seq, out, expr, origin, effects);
                }
                if is_last_inst
                    && has_trap_edge
                    && op_idx + 1 == inst.decoded.ops.len()
                    && let Some(name) = self.info.user_op_name(user_op)
                    && is_trap_userop(name)
                {
                    return Ok(Some(Terminator::Trap(name.to_string())));
                }
            }
            PcodeOp::Return => {
                return Ok(Some(self.make_return_terminator()));
            }
            _ => {
                self.lower_pure_op(seq, op, origin, effects);
            }
        }
        Ok(None)
    }

    fn resolve_intra_target(
        &self,
        decoded: &DecodedInst,
        op_idx: usize,
        target: Varnode,
        inst_next: Option<Address>,
        allow_inst_start: bool,
    ) -> Option<usize> {
        let op_count = decoded.ops.len();
        if target.space == self.info.const_space {
            let delta = sign_extend_offset(target.offset, target.size);
            let resolved = i128::from(op_idx as u64) + i128::from(delta);
            if resolved >= 0 && resolved <= i128::from(op_count as u64) {
                return Some(resolved as usize);
            }
            return None;
        }
        if decoded.delay_slot_bytes != 0 {
            return None;
        }
        let mapped = map_target_address(self.info, self.view, decoded.addr.space, target);
        if mapped.space != decoded.addr.space {
            return None;
        }
        if decoded
            .context_commits
            .iter()
            .any(|&(a, m, _)| a == mapped && !m.is_zero())
        {
            return None;
        }
        if let Some(next) = inst_next
            && op_idx + 1 < op_count
            && mapped == next
        {
            return Some(op_count);
        }
        if allow_inst_start && mapped == decoded.addr {
            return Some(0);
        }
        None
    }

    fn resolve_edge_block(
        &self,
        addr: Address,
        ctx: Option<gndli_sleigh::ContextState>,
    ) -> Option<BlockId> {
        let (norm, norm_ctx, _) =
            normalize_arm_interwork(self.info, addr, ctx.unwrap_or(self.info.default_context));
        if ctx.is_some()
            && let Some(&id) = self.key_to_block.get(&(norm, norm_ctx))
        {
            return Some(id);
        }
        self.addr_to_block.get(&norm).copied()
    }

    fn resolve_external_branch(
        &mut self,
        inst: &LiftedInst,
        bb: &BasicBlock,
        target_vn: Varnode,
        effects: &mut Vec<crate::ir::EffectId>,
        origin: Option<Address>,
    ) -> Terminator {
        let mapped = map_target_address(self.info, self.view, inst.decoded.addr.space, target_vn);
        let (norm, _, _) = normalize_arm_interwork(self.info, mapped, self.info.default_context);
        // Prefer context recorded on the matching CfgEdge of this block.
        let edge_ctx = bb
            .edges
            .iter()
            .find(|e| {
                matches!(e.kind, CfgEdgeKind::Branch | CfgEdgeKind::CondTrue)
                    && e.target.is_some_and(|t| {
                        let (nt, _, _) =
                            normalize_arm_interwork(self.info, t, self.info.default_context);
                        nt == norm
                    })
            })
            .and_then(|e| e.target_context);

        if crate::lower_call::is_plt_or_thunk_target(self.view, self.lifted.entry, norm) {
            return self.emit_direct_tail_call(norm, origin, effects);
        }
        if let Some(id) = self.resolve_edge_block(norm, edge_ctx) {
            return Terminator::Jump(id);
        }
        // Tail-call to another known function outside the lifted CFG.
        if self.view.function_at(norm).is_some() {
            return self.emit_direct_tail_call(norm, origin, effects);
        }
        self.func.push_diag(
            IrDiagnosticKind::MissingBlockTarget,
            origin,
            format!("branch target {norm} not present in lifted function"),
        );
        Terminator::Trap(format!("missing target {norm}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gndli_core::{AddressSpaceId, DEFAULT_RAM_SPACE};

    fn empty_mid() -> MidFunc {
        MidFunc {
            name: "t".to_string(),
            entry_addr: Address::new(DEFAULT_RAM_SPACE, 0x1000),
            addr_bits: 64,
            big_endian: false,
            entry: BlockId(0),
            entry_mem: MemVer(0),
            mem_versions: 1,
            values: Vec::new(),
            exprs: Vec::new(),
            effects: Vec::new(),
            origin_addrs: Vec::new(),
            slots: Vec::new(),
            load_guards: Vec::new(),
            high_vars: Vec::new(),
            blocks: BTreeMap::new(),
            params: Vec::new(),
            returns: Vec::new(),
            diagnostics: Vec::new(),
            sp_reg: None,
            fp_reg: None,
            extrapop: 0,
            stack_growth_positive: false,
            default_space: DEFAULT_RAM_SPACE,
            register_space: AddressSpaceId(1),
            unique_space: AddressSpaceId(2),
            const_space: AddressSpaceId(3),
        }
    }

    #[test]
    fn ir1_resolve_local_const_offset_stops_at_redef_and_masks() {
        let mut f = empty_mid();
        let v0 = ValueId(0);
        let v1 = ValueId(1);
        let c16 = f.const_expr(64, 0x10);
        let c32 = f.const_expr(64, 0x20);
        let ev0 = f.value_expr(v0);
        let ev1 = f.value_expr(v1);
        // v0 = 0x10; v1 = v0; v0 = 0x20; -> resolving v1 must yield 0x10, not 0x20!
        let e0 = f.alloc_effect(EffectOp::Assign { dst: v0, expr: c16 }, None);
        let e1 = f.alloc_effect(EffectOp::Assign { dst: v1, expr: ev0 }, None);
        let e2 = f.alloc_effect(EffectOp::Assign { dst: v0, expr: c32 }, None);
        assert_eq!(
            resolve_local_const_offset(&f, ev1, &[e0, e1, e2]),
            Some(0x10)
        );
        // Non-Assign def (Load) overwriting v0 must fail closed instead of seeing earlier 0x10.
        let e_ld = f.alloc_effect(
            EffectOp::Load {
                dst: v0,
                space: DEFAULT_RAM_SPACE,
                addr: c16,
                size: 8,
                mem: MemVer(0),
                volatile: false,
            },
            None,
        );
        assert_eq!(resolve_local_const_offset(&f, ev0, &[e0, e_ld]), None);
        // Unmasked Const is masked to `bits`; `bits == 0` and `bits > 128` return None.
        let c_unmasked = f.alloc_expr(PureExpr::Const {
            bits: 8,
            value: 0x1234,
        });
        assert_eq!(resolve_local_const_offset(&f, c_unmasked, &[]), Some(0x34));
        let c_zero = f.alloc_expr(PureExpr::Const { bits: 0, value: 0 });
        assert_eq!(resolve_local_const_offset(&f, c_zero, &[]), None);
        let c_wide = f.alloc_expr(PureExpr::Const {
            bits: 129,
            value: 1,
        });
        assert_eq!(resolve_local_const_offset(&f, c_wide, &[]), None);
    }
}

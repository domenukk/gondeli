//! Display formatting and P-Code emission over resolved `.sla` v4 parse trees.

use gndli_core::{Address, Varnode};

use crate::error::SleighError;
use crate::model::{PcodeInst, PcodeOp, UserOpId};
use crate::sla_v4::arena::{NONE_U32, PrintPieceView};
use crate::sla_v4::exec::{FixedHandle, MAX_EXEC_DEPTH, NodeKind, ParseTree, read_context_field};
use crate::sla_v4::model::{
    ConstTpl, ConstructTpl, HandleTpl, MAX_TPL_LABELS, SymbolKind, VarnodeTpl,
};

// Ghidra pseudo-opcode overlays for constructor build directives.
const OP_BUILD: u32 = 60;
const OP_DELAY_SLOT: u32 = 61;
const OP_LABELBUILD: u32 = 65;
const OP_CROSSBUILD: u32 = 66;

// `ConstTpl::Handle` `select` values.
const SEL_SPACE: u8 = 0;
const SEL_OFFSET: u8 = 1;
const SEL_SIZE: u8 = 2;
const SEL_OFFSET_PLUS: u8 = 3;

fn trim_in_place(s: &mut String) {
    let end = s.trim_end().len();
    s.truncate(end);
    let start = s.len() - s.trim_start().len();
    if start > 0 {
        s.drain(..start);
    }
}

impl<'a> ParseTree<'a> {
    pub(super) fn format_display(&self) -> Result<(String, String), SleighError> {
        let mut mnem = String::new();
        let mut ops = String::new();
        self.print_root_mnemonic(self.root_idx, &mut mnem, 0)?;
        self.print_root_body(self.root_idx, &mut ops, 0)?;
        trim_in_place(&mut mnem);
        trim_in_place(&mut ops);
        Ok((mnem, ops))
    }

    fn print_root_mnemonic(
        &self,
        node_idx: usize,
        out: &mut String,
        depth: usize,
    ) -> Result<(), SleighError> {
        if depth >= MAX_EXEC_DEPTH {
            return Ok(());
        }
        let Some(ctor) = self.ctor_of(node_idx) else {
            return Ok(());
        };
        let arena = &self.spec.arena;
        let pieces = ctor.print_pieces.slice(&arena.print_pieces);
        let end = if ctor.first_whitespace >= 0 {
            (ctor.first_whitespace as usize).min(pieces.len())
        } else {
            pieces.len()
        };
        for piece in &pieces[..end] {
            match piece.view(&arena.strings) {
                PrintPieceView::Literal(s) => out.push_str(s),
                PrintPieceView::Operand(idx) => {
                    if let Some(cid) = self.child_at(node_idx, idx) {
                        self.print_root_mnemonic(cid, out, depth + 1)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn print_root_body(
        &self,
        node_idx: usize,
        out: &mut String,
        depth: usize,
    ) -> Result<(), SleighError> {
        if depth >= MAX_EXEC_DEPTH {
            return Ok(());
        }
        let Some(ctor) = self.ctor_of(node_idx) else {
            return Ok(());
        };
        let arena = &self.spec.arena;
        let pieces = ctor.print_pieces.slice(&arena.print_pieces);
        let start = if ctor.first_whitespace >= 0 {
            (ctor.first_whitespace as usize + 1).min(pieces.len())
        } else {
            pieces.len()
        };
        for piece in &pieces[..start.min(pieces.len())] {
            if let PrintPieceView::Operand(idx) = piece.view(&arena.strings)
                && let Some(cid) = self.child_at(node_idx, idx)
                && matches!(self.nodes[cid].kind, NodeKind::Subtable { .. })
            {
                self.print_root_body(cid, out, depth + 1)?;
            }
        }
        for piece in &pieces[start..] {
            match piece.view(&arena.strings) {
                PrintPieceView::Literal(s) => out.push_str(s),
                PrintPieceView::Operand(idx) => {
                    self.print_operand(node_idx, idx, out, depth + 1)?;
                }
            }
        }
        Ok(())
    }

    fn print_operand(
        &self,
        parent_idx: usize,
        op_idx: u32,
        out: &mut String,
        depth: usize,
    ) -> Result<(), SleighError> {
        if depth >= MAX_EXEC_DEPTH {
            return Ok(());
        }
        let Some(cid) = self.child_at(parent_idx, op_idx) else {
            return Ok(());
        };
        match &self.nodes[cid].kind {
            NodeKind::Subtable { .. } => {
                if let Some(ctor) = self.ctor_of(cid) {
                    let arena = &self.spec.arena;
                    for piece in ctor.print_pieces.slice(&arena.print_pieces) {
                        match piece.view(&arena.strings) {
                            PrintPieceView::Literal(s) => out.push_str(s),
                            PrintPieceView::Operand(i) => {
                                self.print_operand(cid, i, out, depth + 1)?
                            }
                        }
                    }
                }
            }
            NodeKind::Leaf { op_sym_id } => {
                let Some(op) = self.operand_sym(*op_sym_id) else {
                    return Ok(());
                };
                if op.subsym_id != NONE_U32 {
                    self.print_symbol(op.subsym_id, cid, out, depth + 1)?;
                } else if op.def_expr != NONE_U32 {
                    let v = self.eval_expr(op.def_expr, cid, depth + 1)?;
                    format_signed_hex(v, out);
                }
            }
        }
        Ok(())
    }

    fn print_symbol(
        &self,
        sym_id: u32,
        node_idx: usize,
        out: &mut String,
        depth: usize,
    ) -> Result<(), SleighError> {
        let Some(sym) = self.spec.symbols.get(sym_id as usize) else {
            return Ok(());
        };
        let arena = &self.spec.arena;
        match sym.kind {
            SymbolKind::Varnode { .. } => out.push_str(arena.str(sym.name)),
            SymbolKind::Name { expr, names } => {
                let idx = self.eval_expr(expr, node_idx, depth + 1)? as usize;
                if let Some(&nm) = names.slice(&arena.name_spans).get(idx) {
                    out.push_str(arena.str(nm));
                }
            }
            SymbolKind::VarList { expr, varnode_ids } => {
                let idx = self.eval_expr(expr, node_idx, depth + 1)? as usize;
                if let Some(vid) = varnode_ids
                    .slice(&arena.var_lists)
                    .get(idx)
                    .copied()
                    .filter(|&id| id != NONE_U32)
                    && let Some(vs) = self.spec.symbols.get(vid as usize)
                {
                    out.push_str(arena.str(vs.name));
                }
            }
            SymbolKind::Value { expr } => {
                let v = self.eval_expr(expr, node_idx, depth + 1)?;
                format_signed_hex(v, out);
            }
            SymbolKind::Context { field_idx, .. } => {
                let v = read_context_field(&self.ctx_words, arena.fields[field_idx as usize]);
                format_signed_hex(v, out);
            }
            SymbolKind::ValueMap { expr, values } => {
                let idx = self.eval_expr(expr, node_idx, depth + 1)? as usize;
                let v = values
                    .slice(&arena.value_maps)
                    .get(idx)
                    .copied()
                    .unwrap_or(0);
                format_signed_hex(v, out);
            }
            SymbolKind::Start => format_unsigned_hex(self.inst_start, out),
            SymbolKind::End => format_unsigned_hex(self.inst_next, out),
            SymbolKind::Next2 => format_unsigned_hex(self.inst_next2, out),
            SymbolKind::Epsilon => {}
            _ => {}
        }
        Ok(())
    }

    pub(super) fn emit_pcode(
        &mut self,
        delay_trees: &mut [ParseTree<'a>],
    ) -> Result<Vec<PcodeInst>, SleighError> {
        let mut ops = Vec::with_capacity(8);
        let root = self.root_idx;
        let Some(ctor) = self.ctor_of(root) else {
            return Ok(ops);
        };
        if ctor.main_tpl != NONE_U32 {
            let tpl = &self.spec.arena.construct_tpls[ctor.main_tpl as usize];
            self.emit_construct_tpl(root, tpl, delay_trees, &mut ops, 0)?;
        }
        Ok(ops)
    }

    fn emit_construct_tpl(
        &mut self,
        node_idx: usize,
        tpl: &'a ConstructTpl,
        delay_trees: &mut [ParseTree<'a>],
        ops: &mut Vec<PcodeInst>,
        depth: usize,
    ) -> Result<(), SleighError> {
        if depth >= MAX_EXEC_DEPTH {
            return Err(SleighError::PcodeEmit {
                addr: self.addr,
                detail: "p-code emission exceeded recursion depth".to_string(),
            });
        }
        if tpl.num_labels > MAX_TPL_LABELS {
            return Err(SleighError::PcodeEmit {
                addr: self.addr,
                detail: format!(
                    "template label count {} exceeds limit {MAX_TPL_LABELS}",
                    tpl.num_labels
                ),
            });
        }
        let mut labels: Vec<Option<usize>> = vec![None; tpl.num_labels as usize];
        let mut rel_refs: Vec<(usize, u32)> = Vec::new();

        let arena = &self.spec.arena;
        for op_tpl in tpl.ops.slice(&arena.op_tpls) {
            let op_inputs = op_tpl.inputs.slice(&arena.varnode_tpls);
            match op_tpl.code {
                OP_BUILD => {
                    let Some(&first) = op_inputs.first() else {
                        continue;
                    };
                    let ConstTpl::Real(op_idx) = arena.unpack_const(first.offset) else {
                        continue;
                    };
                    self.build_operand(
                        node_idx,
                        op_idx as u32,
                        tpl.section_id,
                        delay_trees,
                        ops,
                        depth + 1,
                    )?;
                }
                OP_DELAY_SLOT => {
                    for dt in delay_trees.iter_mut() {
                        let droot = dt.root_idx;
                        if let Some(dctor) = dt.ctor_of(droot)
                            && dctor.main_tpl != NONE_U32
                        {
                            let dtpl = &dt.spec.arena.construct_tpls[dctor.main_tpl as usize];
                            dt.emit_construct_tpl(droot, dtpl, &mut [], ops, depth + 1)?;
                        }
                    }
                }
                OP_LABELBUILD => {
                    let Some(&first) = op_inputs.first() else {
                        continue;
                    };
                    let ConstTpl::Real(label_id) = arena.unpack_const(first.offset) else {
                        continue;
                    };
                    if let Some(slot) = labels.get_mut(label_id as usize) {
                        *slot = Some(ops.len());
                    }
                }
                OP_CROSSBUILD => {
                    return Err(SleighError::CrossbuildUnsupported { addr: self.addr });
                }
                raw_code => {
                    let pcode_op = map_wire_opcode(self.addr, raw_code)?;
                    let mut out_dynamic: Option<FixedHandle> = None;
                    let mut inputs = Vec::with_capacity(op_inputs.len());
                    let mut target_space = None;
                    let mut user_op = None;
                    let mut pending_rel_label: Option<u32> = None;

                    // Resolve inputs (emitting dynamic LOADs before the op when needed).
                    for (inp_idx, &packed_inp) in op_inputs.iter().enumerate() {
                        let inp_tpl = arena.unpack_varnode(packed_inp);
                        if let ConstTpl::Relative(label_id) = inp_tpl.offset
                            && inp_idx == 0
                        {
                            pending_rel_label = Some(label_id as u32);
                        }
                        if matches!(pcode_op, PcodeOp::Load | PcodeOp::Store) && inp_idx == 0 {
                            let raw_sp =
                                self.eval_const_space(&inp_tpl.offset, node_idx, depth + 1)?;
                            let mapped = self.spec.remap_space(raw_sp).ok_or_else(|| {
                                SleighError::PcodeEmit {
                                    addr: self.addr,
                                    detail: format!("unknown target raw space {raw_sp}"),
                                }
                            })?;
                            target_space = Some(mapped);
                            inputs.push(Varnode {
                                space: self.spec.const_space_mapped(),
                                offset: u64::from(mapped.0),
                                size: 8,
                            });
                            continue;
                        }
                        let vn = self.resolve_input_varnode(&inp_tpl, node_idx, ops, depth + 1)?;
                        inputs.push(vn);
                    }

                    // Resolve output (remembering dynamic handle for trailing STORE).
                    let output = if op_tpl.output != NONE_U32 {
                        let out_tpl =
                            arena.unpack_varnode(arena.varnode_tpls[op_tpl.output as usize]);
                        let (vn, dyn_hand) =
                            self.resolve_output_varnode(&out_tpl, node_idx, depth + 1)?;
                        out_dynamic = dyn_hand;
                        Some(vn)
                    } else {
                        None
                    };

                    if pcode_op == PcodeOp::CallOther
                        && let Some(first) = inputs.first()
                    {
                        user_op = Some(UserOpId(first.offset as u32));
                    }

                    let op_idx = ops.len();
                    if let Some(lbl) = pending_rel_label {
                        rel_refs.push((op_idx, lbl));
                    }
                    ops.push(PcodeInst {
                        op: pcode_op,
                        output,
                        inputs,
                        target_space,
                        user_op,
                    });

                    if let Some(hand) = out_dynamic {
                        self.emit_dynamic_store(hand, ops)?;
                    }
                }
            }
        }

        // Patch template-local relative branch labels to signed op deltas.
        let const_sp = self.spec.const_space_mapped();
        for (op_idx, label_id) in rel_refs {
            let target = labels
                .get(label_id as usize)
                .copied()
                .flatten()
                .ok_or_else(|| SleighError::PcodeEmit {
                    addr: self.addr,
                    detail: format!("unresolved relative label {label_id}"),
                })?;
            let delta = (target as i64) - (op_idx as i64);
            if let Some(inst) = ops.get_mut(op_idx)
                && let Some(first) = inst.inputs.first_mut()
            {
                first.space = const_sp;
                first.offset = delta as u64;
                first.size = 4;
            }
        }

        if tpl.result != NONE_U32 {
            let res_tpl = arena.unpack_handle(arena.handle_tpls[tpl.result as usize]);
            let handle = self.eval_handle_tpl(&res_tpl, node_idx, depth + 1)?;
            self.nodes[node_idx].handle = handle;
        }
        Ok(())
    }

    fn build_operand(
        &mut self,
        parent_idx: usize,
        op_idx: u32,
        section_id: i32,
        delay_trees: &mut [ParseTree<'a>],
        ops: &mut Vec<PcodeInst>,
        depth: usize,
    ) -> Result<(), SleighError> {
        let Some(cid) = self.child_at(parent_idx, op_idx) else {
            return Ok(());
        };
        match &self.nodes[cid].kind {
            NodeKind::Subtable { .. } => {
                let Some(ctor) = self.ctor_of(cid) else {
                    return Ok(());
                };
                let arena = &self.spec.arena;
                let tpl_idx = if section_id < 0 {
                    ctor.main_tpl
                } else {
                    ctor.named_tpls
                        .slice(&arena.named_tpls)
                        .iter()
                        .find(|nt| nt.section_id == section_id as u32)
                        .map_or(NONE_U32, |nt| nt.tpl_idx)
                };
                if tpl_idx != NONE_U32 {
                    let t = &arena.construct_tpls[tpl_idx as usize];
                    self.emit_construct_tpl(cid, t, delay_trees, ops, depth + 1)?;
                } else if section_id >= 0 {
                    let count = ctor.operands.len();
                    for i in 0..count {
                        self.build_operand(cid, i as u32, section_id, delay_trees, ops, depth + 1)?;
                    }
                }
            }
            NodeKind::Leaf { op_sym_id } => {
                let sid = *op_sym_id;
                let hand = self.resolve_leaf_handle(sid, cid, depth + 1)?;
                self.nodes[cid].handle = hand;
            }
        }
        Ok(())
    }

    pub(super) fn ensure_child_handle(
        &mut self,
        parent_idx: usize,
        op_idx: u32,
        depth: usize,
    ) -> Result<FixedHandle, SleighError> {
        let Some(cid) = self.child_at(parent_idx, op_idx) else {
            return Ok(FixedHandle::default());
        };
        if self.nodes[cid].handle.space.is_none() {
            if let NodeKind::Leaf { op_sym_id } = self.nodes[cid].kind {
                let hand = self.resolve_leaf_handle(op_sym_id, cid, depth + 1)?;
                self.nodes[cid].handle = hand;
            } else if let Some(ctor) = self.ctor_of(cid)
                && ctor.main_tpl != NONE_U32
            {
                let arena = &self.spec.arena;
                let tpl = &arena.construct_tpls[ctor.main_tpl as usize];
                if tpl.result != NONE_U32 {
                    let res = arena.unpack_handle(arena.handle_tpls[tpl.result as usize]);
                    let hand = self.eval_handle_tpl(&res, cid, depth + 1)?;
                    self.nodes[cid].handle = hand;
                }
            }
        }
        Ok(self.nodes[cid].handle)
    }

    fn resolve_input_varnode(
        &mut self,
        tpl: &VarnodeTpl,
        node_idx: usize,
        ops: &mut Vec<PcodeInst>,
        depth: usize,
    ) -> Result<Varnode, SleighError> {
        if let Some(hand) = self.dynamic_handle_of(tpl, node_idx, depth)? {
            self.emit_dynamic_load(hand, ops)?;
        }
        self.materialize_varnode(tpl, node_idx, depth)
    }

    fn resolve_output_varnode(
        &mut self,
        tpl: &VarnodeTpl,
        node_idx: usize,
        depth: usize,
    ) -> Result<(Varnode, Option<FixedHandle>), SleighError> {
        let dyn_hand = self.dynamic_handle_of(tpl, node_idx, depth)?;
        let vn = self.materialize_varnode(tpl, node_idx, depth)?;
        Ok((vn, dyn_hand))
    }

    fn dynamic_handle_of(
        &mut self,
        tpl: &VarnodeTpl,
        node_idx: usize,
        depth: usize,
    ) -> Result<Option<FixedHandle>, SleighError> {
        if let (
            ConstTpl::Handle {
                index: si,
                select: SEL_SPACE,
                ..
            },
            ConstTpl::Handle {
                index: oi,
                select: SEL_OFFSET | SEL_OFFSET_PLUS,
                ..
            },
        ) = (tpl.space, tpl.offset)
            && si == oi
        {
            let hand = self.ensure_child_handle(node_idx, si, depth)?;
            if hand.offset_space.is_some() {
                return Ok(Some(hand));
            }
        }
        Ok(None)
    }

    fn materialize_varnode(
        &mut self,
        tpl: &VarnodeTpl,
        node_idx: usize,
        depth: usize,
    ) -> Result<Varnode, SleighError> {
        let raw_space = self.eval_const_space(&tpl.space, node_idx, depth)?;
        let mut offset = self.eval_const_val(&tpl.offset, node_idx, depth)?;
        let size = self.eval_const_val(&tpl.size, node_idx, depth)? as u32;
        if let Some(rs) = self.spec.raw_space(raw_space) {
            if raw_space != 0 {
                offset = rs.wrap_offset(offset);
            }
            Ok(Varnode {
                space: rs.mapped_id,
                offset,
                size: size.max(1),
            })
        } else {
            Err(SleighError::PcodeEmit {
                addr: self.addr,
                detail: format!("varnode references unknown raw space {raw_space}"),
            })
        }
    }

    fn emit_dynamic_load(
        &self,
        hand: FixedHandle,
        ops: &mut Vec<PcodeInst>,
    ) -> Result<(), SleighError> {
        let target_raw = hand.space.unwrap_or(self.spec.default_space_raw);
        let ptr_raw = hand.offset_space.unwrap_or(0);
        let target_mapped =
            self.spec
                .remap_space(target_raw)
                .ok_or_else(|| SleighError::PcodeEmit {
                    addr: self.addr,
                    detail: format!("unknown dynamic load space {target_raw}"),
                })?;
        let ptr_mapped = self
            .spec
            .remap_space(ptr_raw)
            .ok_or_else(|| SleighError::PcodeEmit {
                addr: self.addr,
                detail: format!("unknown dynamic ptr space {ptr_raw}"),
            })?;
        let tmp_mapped =
            self.spec
                .remap_space(hand.temp_space)
                .ok_or_else(|| SleighError::PcodeEmit {
                    addr: self.addr,
                    detail: format!("unknown dynamic temp space {}", hand.temp_space),
                })?;
        ops.push(PcodeInst {
            op: PcodeOp::Load,
            output: Some(Varnode {
                space: tmp_mapped,
                offset: hand.temp_offset,
                size: hand.size.max(1),
            }),
            inputs: vec![
                Varnode {
                    space: self.spec.const_space_mapped(),
                    offset: u64::from(target_mapped.0),
                    size: 8,
                },
                Varnode {
                    space: ptr_mapped,
                    offset: hand.offset_offset,
                    size: hand.offset_size.max(1),
                },
            ],
            target_space: Some(target_mapped),
            user_op: None,
        });
        Ok(())
    }

    fn emit_dynamic_store(
        &self,
        hand: FixedHandle,
        ops: &mut Vec<PcodeInst>,
    ) -> Result<(), SleighError> {
        let target_raw = hand.space.unwrap_or(self.spec.default_space_raw);
        let ptr_raw = hand.offset_space.unwrap_or(0);
        let target_mapped =
            self.spec
                .remap_space(target_raw)
                .ok_or_else(|| SleighError::PcodeEmit {
                    addr: self.addr,
                    detail: format!("unknown dynamic store space {target_raw}"),
                })?;
        let ptr_mapped = self
            .spec
            .remap_space(ptr_raw)
            .ok_or_else(|| SleighError::PcodeEmit {
                addr: self.addr,
                detail: format!("unknown dynamic ptr space {ptr_raw}"),
            })?;
        let tmp_mapped =
            self.spec
                .remap_space(hand.temp_space)
                .ok_or_else(|| SleighError::PcodeEmit {
                    addr: self.addr,
                    detail: format!("unknown dynamic temp space {}", hand.temp_space),
                })?;
        ops.push(PcodeInst {
            op: PcodeOp::Store,
            output: None,
            inputs: vec![
                Varnode {
                    space: self.spec.const_space_mapped(),
                    offset: u64::from(target_mapped.0),
                    size: 8,
                },
                Varnode {
                    space: ptr_mapped,
                    offset: hand.offset_offset,
                    size: hand.offset_size.max(1),
                },
                Varnode {
                    space: tmp_mapped,
                    offset: hand.temp_offset,
                    size: hand.size.max(1),
                },
            ],
            target_space: Some(target_mapped),
            user_op: None,
        });
        Ok(())
    }

    fn eval_handle_tpl(
        &mut self,
        tpl: &HandleTpl,
        node_idx: usize,
        depth: usize,
    ) -> Result<FixedHandle, SleighError> {
        let mut hand = FixedHandle::default();
        if matches!(tpl.ptr_space, ConstTpl::Real(_)) {
            // Unstarred export: forward existing dynamic handle metadata when present.
            if let ConstTpl::Handle { index, select, .. } = tpl.space {
                let child = self.ensure_child_handle(node_idx, index, depth)?;
                hand.space = match select {
                    SEL_SPACE => child.space,
                    _ => Some(self.eval_const_space(&tpl.space, node_idx, depth)?),
                };
            } else {
                hand.space = Some(self.eval_const_space(&tpl.space, node_idx, depth)?);
            }
            hand.size = self.eval_const_val(&tpl.size, node_idx, depth)? as u32;
            match tpl.ptr_offset {
                ConstTpl::Handle {
                    index,
                    select: SEL_OFFSET,
                    ..
                } => {
                    let child = self.ensure_child_handle(node_idx, index, depth)?;
                    hand.offset_space = child.offset_space;
                    hand.offset_offset = child.offset_offset;
                    hand.offset_size = child.offset_size;
                    hand.temp_space = child.temp_space;
                    hand.temp_offset = child.temp_offset;
                }
                _ => {
                    hand.offset_offset = self.eval_const_val(&tpl.ptr_offset, node_idx, depth)?;
                }
            }
        } else {
            let sp = self.eval_const_space(&tpl.space, node_idx, depth)?;
            hand.space = Some(sp);
            hand.size = self.eval_const_val(&tpl.size, node_idx, depth)? as u32;
            hand.offset_offset = self.eval_const_val(&tpl.ptr_offset, node_idx, depth)?;
            let ptr_sp = self.eval_const_space(&tpl.ptr_space, node_idx, depth)?;
            if ptr_sp == 0 {
                // Constant pointer becomes a static byte-offset handle in `sp`.
                hand.offset_space = None;
                if let Some(rs) = self.spec.raw_space(sp) {
                    hand.offset_offset =
                        rs.wrap_offset(hand.offset_offset.wrapping_mul(u64::from(rs.wordsize)));
                }
            } else {
                hand.offset_space = Some(ptr_sp);
                hand.offset_size = self.eval_const_val(&tpl.ptr_size, node_idx, depth)? as u32;
                hand.temp_space = self.eval_const_space(&tpl.temp_space, node_idx, depth)?;
                hand.temp_offset = self.eval_const_val(&tpl.temp_offset, node_idx, depth)?;
            }
        }
        Ok(hand)
    }

    fn eval_const_space(
        &mut self,
        ct: &ConstTpl,
        node_idx: usize,
        depth: usize,
    ) -> Result<u32, SleighError> {
        match *ct {
            ConstTpl::SpaceId(id) => Ok(id),
            ConstTpl::CurSpace => Ok(self.spec.default_space_raw),
            ConstTpl::Handle { index, select, .. } => {
                let hand = self.ensure_child_handle(node_idx, index, depth)?;
                match select {
                    SEL_SPACE => {
                        if hand.offset_space.is_none() {
                            Ok(hand.space.unwrap_or(0))
                        } else {
                            Ok(hand.temp_space)
                        }
                    }
                    _ => Ok(0),
                }
            }
            ConstTpl::Real(v) => Ok(v as u32),
            _ => Ok(self.spec.default_space_raw),
        }
    }

    fn eval_const_val(
        &mut self,
        ct: &ConstTpl,
        node_idx: usize,
        depth: usize,
    ) -> Result<u64, SleighError> {
        match *ct {
            ConstTpl::Real(v) => Ok(v),
            ConstTpl::Start => Ok(self.inst_start),
            ConstTpl::Next => Ok(self.inst_next),
            ConstTpl::Next2 => Ok(self.inst_next2),
            ConstTpl::CurSpace => Ok(u64::from(self.spec.default_space_raw)),
            ConstTpl::CurSpaceSize => Ok(self
                .spec
                .raw_space(self.spec.default_space_raw)
                .map_or(8, |s| u64::from(s.addr_bytes))),
            ConstTpl::SpaceId(id) => Ok(u64::from(id)),
            ConstTpl::Relative(v) => Ok(v),
            ConstTpl::FlowRef | ConstTpl::FlowDest => Ok(0),
            ConstTpl::FlowRefSize | ConstTpl::FlowDestSize => Ok(self
                .spec
                .raw_space(self.spec.default_space_raw)
                .map_or(8, |s| u64::from(s.addr_bytes))),
            ConstTpl::Handle {
                index,
                select,
                plus,
            } => {
                let hand = self.ensure_child_handle(node_idx, index, depth)?;
                Ok(match select {
                    SEL_SPACE => {
                        if hand.offset_space.is_none() {
                            u64::from(hand.space.unwrap_or(0))
                        } else {
                            u64::from(hand.temp_space)
                        }
                    }
                    SEL_OFFSET => {
                        if hand.offset_space.is_none() {
                            hand.offset_offset
                        } else {
                            hand.temp_offset
                        }
                    }
                    SEL_SIZE => u64::from(hand.size),
                    SEL_OFFSET_PLUS => {
                        let base = if hand.offset_space.is_none() {
                            hand.offset_offset
                        } else {
                            hand.temp_offset
                        };
                        if hand.space == Some(0) {
                            let shift = 8 * (plus >> 16);
                            if shift >= 64 { 0 } else { base >> shift }
                        } else {
                            base.wrapping_add(plus & 0xffff)
                        }
                    }
                    _ => 0,
                })
            }
        }
    }
}

fn format_signed_hex(v: i64, out: &mut String) {
    use std::fmt::Write;
    if v < 0 {
        let _ok = write!(out, "-{:#x}", v.unsigned_abs());
    } else {
        let _ok = write!(out, "{:#x}", v as u64);
    }
}

fn format_unsigned_hex(v: u64, out: &mut String) {
    use std::fmt::Write;
    let _ok = write!(out, "{v:#x}");
}

fn map_wire_opcode(addr: Address, code: u32) -> Result<PcodeOp, SleighError> {
    let op = match code {
        1 => PcodeOp::Copy,
        2 => PcodeOp::Load,
        3 => PcodeOp::Store,
        4 => PcodeOp::Branch,
        5 => PcodeOp::CBranch,
        6 => PcodeOp::BranchInd,
        7 => PcodeOp::Call,
        8 => PcodeOp::CallInd,
        9 => PcodeOp::CallOther,
        10 => PcodeOp::Return,
        11 => PcodeOp::IntEqual,
        12 => PcodeOp::IntNotEqual,
        13 => PcodeOp::IntSLess,
        14 => PcodeOp::IntSLessEqual,
        15 => PcodeOp::IntLess,
        16 => PcodeOp::IntLessEqual,
        17 => PcodeOp::IntZExt,
        18 => PcodeOp::IntSExt,
        19 => PcodeOp::IntAdd,
        20 => PcodeOp::IntSub,
        21 => PcodeOp::IntCarry,
        22 => PcodeOp::IntSCarry,
        23 => PcodeOp::IntSBorrow,
        24 => PcodeOp::Int2Comp,
        25 => PcodeOp::IntNegate,
        26 => PcodeOp::IntXor,
        27 => PcodeOp::IntAnd,
        28 => PcodeOp::IntOr,
        29 => PcodeOp::IntLeft,
        30 => PcodeOp::IntRight,
        31 => PcodeOp::IntSRight,
        32 => PcodeOp::IntMult,
        33 => PcodeOp::IntDiv,
        34 => PcodeOp::IntSDiv,
        35 => PcodeOp::IntRem,
        36 => PcodeOp::IntSRem,
        37 => PcodeOp::BoolNegate,
        38 => PcodeOp::BoolXor,
        39 => PcodeOp::BoolAnd,
        40 => PcodeOp::BoolOr,
        41 => PcodeOp::FloatEqual,
        42 => PcodeOp::FloatNotEqual,
        43 => PcodeOp::FloatLess,
        44 => PcodeOp::FloatLessEqual,
        46 => PcodeOp::FloatNaN,
        47 => PcodeOp::FloatAdd,
        48 => PcodeOp::FloatDiv,
        49 => PcodeOp::FloatMult,
        50 => PcodeOp::FloatSub,
        51 => PcodeOp::FloatNeg,
        52 => PcodeOp::FloatAbs,
        53 => PcodeOp::FloatSqrt,
        54 => PcodeOp::FloatInt2Float,
        55 => PcodeOp::FloatFloat2Float,
        56 => PcodeOp::FloatTrunc,
        57 => PcodeOp::FloatCeil,
        58 => PcodeOp::FloatFloor,
        59 => PcodeOp::FloatRound,
        62 => PcodeOp::Piece,
        63 => PcodeOp::SubPiece,
        70 => PcodeOp::Insert,
        71 => PcodeOp::ZPull,
        72 => PcodeOp::PopCount,
        73 => PcodeOp::LzCount,
        74 => PcodeOp::SPull,
        other => {
            return Err(SleighError::InvariantViolation {
                addr,
                detail: format!("unsupported P-Code wire opcode {other} in .sla v4"),
            });
        }
    };
    Ok(op)
}

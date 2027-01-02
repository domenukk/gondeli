// SPDX-License-Identifier: MIT OR Apache-2.0
//! WebAssembly instruction emission for single blocks, self-loops, and structured superblocks.

#![cfg(feature = "cit-runtime")]

use std::borrow::Cow;
use std::collections::BTreeMap;

use cit::wasm::{BlockType, Function, Instruction as I, ValType, mem_arg_unaligned as mau};
use gndli_sleigh::PcodeOp;

use crate::abi::JitExitReason;
use crate::pcode_opt::{
    BranchTarget, MAX_UNDO_SLOTS, OptBlock, OptDest, OptInst, OptInstKind, OptOp, OptOperand,
    UndoSlot, width_mask,
};

use super::alu::{
    emit_alu, emit_alu_i32_cond, emit_div_rem, is_i32_cond_op, try_emit_fused_reg4_to_8,
};
use super::float::{
    FloatEmitArgs, FloatExtEmitArgs, emit_float_ext_op, emit_float_op, is_float_ext_supported,
};
use super::pin::{
    WasmPinPlan, assign_inst_uniques, block_has_self_edge, find_latch_block, is_inst_supported,
    is_unique_dead_after, unit_has_cycle,
};
use super::tlb::{
    emit_load_ram_op, emit_load_ram_pair_op, emit_load_tlb_base, emit_store_ram_op,
    emit_store_ram_pair_op, emit_store_ram_span_op,
};
use super::{HelperFuncs, WasmCompileOptions, wasm_ctx_off as ctx_off};

// Parameter & local indices inside `run(regs_base: i32, ctx_base: i32) -> i32`:
pub(super) const LOC_REGS_BASE: u32 = 0; // param i32
pub(super) const LOC_CTX_BASE: u32 = 1; // param i32
pub(super) const LOC_UNIQ_BASE: u32 = 2; // i32
const LOC_DISPATCH: u32 = 3; // i32
pub(super) const LOC_TMP_A: u32 = 4; // i64
pub(super) const LOC_TMP_B: u32 = 5; // i64
pub(super) const LOC_TMP_C: u32 = 6; // i64
pub(super) const LOC_STATUS: u32 = 7; // i32
pub(super) const LOC_SMC: u32 = 8; // i32
const LOC_BUDGET: u32 = 9; // i64
const LOC_EXEC: u32 = 10; // i64
pub(super) const LOC_TLB_BASE: u32 = 11; // i32 (loaded only when enable_tlb)
pub(super) const LOC_TLB_SLOT: u32 = 12; // i32
pub(super) const LOC_ADDR: u32 = 13; // i64
pub(super) const LOC_VAL: u32 = 14; // i64
const LOC_UNDO_BASE: u32 = 15; // 16 x i64 undo locals (15..=30)
const LOC_EXTRA_BASE: u32 = LOC_UNDO_BASE + (MAX_UNDO_SLOTS as u32);

/// Result returned by [`emit_unit_function`].
pub(super) struct EmittedUnit {
    pub(super) func: Function,
    pub(super) has_self_loop: bool,
    pub(super) exit_targets: Vec<u64>,
}

struct BlockEntry {
    entry_pc: u64,
    ctx_w0: u32,
    insn_count: u64,
}

pub(super) struct MemSlowCtx<'a> {
    pub(super) inst_pc: u64,
    pub(super) entry_ctx_w0: u32,
    pub(super) retired_before: u64,
    pub(super) size: u8,
    pub(super) undo_slots: &'a [UndoSlot],
}

struct EmitTarget {
    from_idx: usize,
    target_pc: u64,
    next_ctx_w0: u32,
    retired: u64,
}

struct ArmBranchIndArgs {
    from_idx: usize,
    target: OptOperand,
    tmode: OptOperand,
    tmode_bit: u32,
    addr_mask: u64,
    base_ctx_w0: u32,
    retired: u64,
}

pub(super) struct AluArgs {
    pub(super) opcode: PcodeOp,
    pub(super) dst_size: u8,
    pub(super) lhs: OptOperand,
    pub(super) rhs: Option<OptOperand>,
}

#[derive(Clone, Copy)]
struct IntraBlockEntry {
    target_op: usize,
    depth: u32,
}

/// Internal emission flags beyond public [`WasmCompileOptions`].
#[derive(Clone, Copy, Default)]
pub(super) struct EmitInternalOpts<'a> {
    pub(super) assume_tlb_non_null: bool,
    pub(super) call_return_pcs: &'a [u64],
}

/// Mutable Wasm function builder tracking structured control-flow nesting depth.
pub(super) struct EmitState<'b> {
    func: Function,
    pub(super) helpers: HelperFuncs,
    pub(super) enable_tlb: bool,
    pub(super) assume_tlb_non_null: bool,
    pub(super) is_32bit_guest: bool,
    enable_self_loop: bool,
    strict_fp: bool,
    multi_block: bool,
    depth: u32,
    exit_level: Option<u32>,
    loop_level: Option<u32>,
    self_loop: Option<(usize, u32)>,
    self_latch: Option<(usize, &'b OptBlock)>,
    inlining_latch: bool,
    any_bailout_call: bool,
    has_self_loop: bool,
    cur_inst_has_store: bool,
    pinned_loaded: bool,
    pub(super) pin: WasmPinPlan,
    pub(super) inst_uniques: Vec<((u32, u8), u32)>,
    intra_blocks: Vec<IntraBlockEntry>,
    pc_to_idx: BTreeMap<u64, usize>,
    entries: Vec<BlockEntry>,
    return_indices: Vec<usize>,
    exit_targets: Vec<u64>,
    pub(super) loc_f32_a: u32,
    pub(super) loc_f32_b: u32,
    pub(super) loc_f64_a: u32,
    pub(super) loc_f64_b: u32,
}

const MAX_INLINE_RETURN_TARGETS: usize = 8;

/// Emits the complete `run(regs_base: i32, ctx_base: i32) -> i32` Wasm function for `blocks`.
pub(super) fn emit_unit_function(
    blocks: &[&OptBlock],
    helpers: HelperFuncs,
    opts: WasmCompileOptions,
    internal: EmitInternalOpts<'_>,
) -> EmittedUnit {
    let multi_block = blocks.len() > 1;
    let single_loop = !multi_block && opts.enable_self_loop && block_has_self_edge(blocks[0]);
    let mut pc_to_idx = BTreeMap::new();
    let mut entries = Vec::with_capacity(blocks.len());
    for (idx, blk) in blocks.iter().enumerate() {
        pc_to_idx.insert(blk.entry_pc, idx);
        entries.push(BlockEntry {
            entry_pc: blk.entry_pc,
            ctx_w0: blk.entry_ctx.words[0],
            insn_count: blk.insts.len() as u64,
        });
    }
    let mut return_indices = Vec::new();
    if multi_block && !internal.call_return_pcs.is_empty() {
        for &ret_pc in internal.call_return_pcs {
            if let Some(&idx) = pc_to_idx.get(&ret_pc)
                && !return_indices.contains(&idx)
            {
                return_indices.push(idx);
                if return_indices.len() >= MAX_INLINE_RETURN_TARGETS {
                    break;
                }
            }
        }
    }
    let has_cycle = single_loop
        || (multi_block
            && opts.enable_self_loop
            && unit_has_cycle(blocks, !return_indices.is_empty()));
    let pin = WasmPinPlan::build(blocks, LOC_EXTRA_BASE, has_cycle);
    let extra_i64 = (MAX_UNDO_SLOTS as u32) + pin.extra_i64_locals();
    let f32_base = LOC_UNDO_BASE + extra_i64;
    let f64_base = f32_base + 2;
    let locals = [
        (2, ValType::I32),
        (3, ValType::I64),
        (2, ValType::I32),
        (2, ValType::I64),
        (2, ValType::I32),
        (2, ValType::I64),
        (extra_i64, ValType::I64),
        (2, ValType::F32),
        (2, ValType::F64),
    ];
    let mut state = EmitState {
        func: Function::new(locals),
        helpers,
        enable_tlb: opts.enable_tlb,
        assume_tlb_non_null: internal.assume_tlb_non_null,
        is_32bit_guest: blocks[0].addr_mask <= u64::from(u32::MAX),
        enable_self_loop: opts.enable_self_loop,
        strict_fp: opts.strict_fp,
        multi_block,
        depth: 0,
        exit_level: None,
        loop_level: None,
        self_loop: None,
        self_latch: None,
        inlining_latch: false,
        any_bailout_call: false,
        has_self_loop: false,
        cur_inst_has_store: false,
        pinned_loaded: false,
        pin,
        inst_uniques: Vec::new(),
        intra_blocks: Vec::new(),
        pc_to_idx,
        entries,
        return_indices,
        exit_targets: Vec::new(),
        loc_f32_a: f32_base,
        loc_f32_b: f32_base + 1,
        loc_f64_a: f64_base,
        loc_f64_b: f64_base + 1,
    };
    state.emit_prologue(blocks[0]);
    state.push_block(BlockType::Empty);
    state.exit_level = Some(state.depth);
    if multi_block {
        state.emit_multi_block_dispatch(blocks);
    } else if single_loop {
        state.push_loop(BlockType::Empty);
        state.loop_level = Some(state.depth);
        state.emit_block_body(0, blocks[0]);
        state.pop_end();
        state.insn(&I::Unreachable);
    } else {
        state.emit_block_body(0, blocks[0]);
    }
    state.pop_end();
    state.exit_level = None;
    state.emit_shared_epilogue();
    debug_assert_eq!(state.depth, 0);
    state.insn(&I::End);
    state.exit_targets.sort_unstable();
    state.exit_targets.dedup();
    EmittedUnit {
        func: state.func,
        has_self_loop: state.has_self_loop,
        exit_targets: state.exit_targets,
    }
}

impl<'b> EmitState<'b> {
    #[inline]
    pub(super) fn insn(&mut self, inst: &I<'_>) {
        self.func.instruction(inst);
    }

    #[inline]
    pub(super) fn insns(&mut self, list: &[I<'_>]) {
        for inst in list {
            self.func.instruction(inst);
        }
    }

    #[inline]
    pub(super) fn push_block(&mut self, ty: BlockType) {
        self.insn(&I::Block(ty));
        self.depth += 1;
    }

    #[inline]
    fn push_loop(&mut self, ty: BlockType) {
        self.insn(&I::Loop(ty));
        self.depth += 1;
    }

    #[inline]
    pub(super) fn push_if(&mut self, ty: BlockType) {
        self.insn(&I::If(ty));
        self.depth += 1;
    }

    #[inline]
    pub(super) fn pop_end(&mut self) {
        self.insn(&I::End);
        self.depth = self.depth.saturating_sub(1);
    }

    fn emit_prologue(&mut self, entry: &OptBlock) {
        self.insns(&[
            I::LocalGet(LOC_CTX_BASE),
            I::I32Load(mau(ctx_off::UNIQUE_BASE)),
        ]);
        self.insns(&[I::LocalSet(LOC_UNIQ_BASE), I::LocalGet(LOC_CTX_BASE)]);
        self.insns(&[
            I::I64Load(mau(ctx_off::ICOUNT_BUDGET)),
            I::LocalSet(LOC_BUDGET),
        ]);
        self.insns(&[
            I::LocalGet(LOC_CTX_BASE),
            I::I64Load(mau(ctx_off::INSNS_EXECUTED)),
        ]);
        self.insn(&I::LocalSet(LOC_EXEC));
        if self.enable_tlb {
            emit_load_tlb_base(self);
        }
        self.insns(&[I::I32Const(0), I::LocalSet(LOC_SMC)]);
        if self.multi_block {
            self.insns(&[I::I32Const(0), I::LocalSet(LOC_DISPATCH)]);
        }
        // Guard icount_budget >= entry.insts.len() before executing any guest instruction.
        let need = entry.insts.len() as i64;
        self.insns(&[I::LocalGet(LOC_BUDGET), I::I64Const(need), I::I64LtU]);
        self.push_if(BlockType::Empty);
        let w0 = entry.entry_ctx.words[0];
        self.emit_return_exit(entry.entry_pc, w0, JitExitReason::BudgetExhausted, 0);
        self.pop_end();
        // Load pinned guest registers once after the entry budget check succeeds.
        for i in 0..self.pin.regs.len() {
            let slot = self.pin.regs[i];
            self.insn(&I::LocalGet(LOC_REGS_BASE));
            self.emit_mem_load_u(u64::from(slot.offset), slot.size);
            self.insn(&I::LocalSet(slot.local));
        }
        self.pinned_loaded = true;
    }

    fn emit_flush_pinned(&mut self) {
        if !self.pinned_loaded {
            return;
        }
        for i in 0..self.pin.regs.len() {
            let slot = self.pin.regs[i];
            if slot.written {
                self.insns(&[I::LocalGet(LOC_REGS_BASE), I::LocalGet(slot.local)]);
                self.emit_mem_store(u64::from(slot.offset), slot.size);
            }
        }
    }

    fn emit_multi_block_dispatch(&mut self, blocks: &[&'b OptBlock]) {
        let count = blocks.len();
        self.push_loop(BlockType::Empty);
        self.loop_level = Some(self.depth);
        for _ in 0..count {
            self.push_block(BlockType::Empty);
        }
        let targets: Vec<u32> = (0..(count - 1) as u32).collect();
        self.insn(&I::LocalGet(LOC_DISPATCH));
        self.insn(&I::BrTable(Cow::Borrowed(&targets), (count - 1) as u32));
        for (idx, blk) in blocks.iter().enumerate() {
            self.pop_end();
            let direct_self = self.enable_self_loop && block_has_self_edge(blk);
            let latch_idx = if self.enable_self_loop && !direct_self {
                find_latch_block(blocks, &self.pc_to_idx, idx)
            } else {
                None
            };
            let wrap_self = direct_self || latch_idx.is_some();
            if wrap_self {
                self.push_loop(BlockType::Empty);
                self.self_loop = Some((idx, self.depth));
                self.self_latch = latch_idx.map(|l| (l, blocks[l]));
            }
            self.emit_block_body(idx, blk);
            if wrap_self {
                self.self_loop = None;
                self.self_latch = None;
                self.pop_end();
            }
        }
        self.pop_end();
        self.insn(&I::Unreachable);
    }

    fn emit_block_body(&mut self, block_idx: usize, opt: &OptBlock) {
        let mut terminated = false;
        for inst in &opt.insts {
            if self.emit_inst(block_idx, inst, opt) {
                terminated = true;
                break;
            }
        }
        if !terminated {
            self.emit_branch_or_exit(EmitTarget {
                from_idx: block_idx,
                target_pc: opt.fallthrough_pc,
                next_ctx_w0: opt.fallthrough_ctx_w0,
                retired: opt.insts.len() as u64,
            });
        }
    }

    fn emit_inst(&mut self, block_idx: usize, inst: &OptInst, opt: &OptBlock) -> bool {
        let retired_before = u64::from(inst.insn_index);
        let retired_after = retired_before + 1;
        let entry_w0 = opt.entry_ctx.words[0];
        let OptInstKind::Ops {
            ops,
            undo_slots,
            has_store,
            ..
        } = &inst.kind
        else {
            self.emit_bailout_return(inst.pc, entry_w0, retired_before);
            return true;
        };
        if !is_inst_supported(&inst.kind) {
            self.emit_bailout_return(inst.pc, entry_w0, retired_before);
            return true;
        }
        for (u_idx, slot) in undo_slots.iter().enumerate() {
            self.emit_load_operand(OptOperand::Reg {
                offset: slot.reg_offset,
                size: slot.size,
            });
            self.insn(&I::LocalSet(LOC_UNDO_BASE + (u_idx as u32)));
        }
        let track_smc = *has_store
            || ops.iter().any(|op| {
                matches!(
                    op,
                    OptOp::StoreRam { .. }
                        | OptOp::StoreRamPair { .. }
                        | OptOp::StoreRamSpan { .. }
                )
            });
        self.cur_inst_has_store = track_smc;
        self.inst_uniques = assign_inst_uniques(
            ops,
            self.pin.uniq_base_local,
            self.pin.uniq_local_count as usize,
        );
        if track_smc {
            self.insns(&[I::I32Const(0), I::LocalSet(LOC_SMC)]);
        }

        // Push one nested Wasm `block` per distinct forward `IntraOp(t)` target (largest target
        // outermost, smallest innermost) so any acyclic intra-instruction CFG lowers cleanly.
        let mut intra_targets: Vec<usize> = Vec::new();
        for op in ops {
            if let OptOp::Branch {
                target: BranchTarget::IntraOp(t),
            }
            | OptOp::CBranch {
                target: BranchTarget::IntraOp(t),
                ..
            } = *op
                && t <= ops.len()
            {
                intra_targets.push(t);
            }
        }
        intra_targets.sort_unstable();
        intra_targets.dedup();
        let has_end_target = intra_targets.last().copied() == Some(ops.len());
        self.intra_blocks.clear();
        for &target_op in intra_targets.iter().rev() {
            self.push_block(BlockType::Empty);
            self.intra_blocks.push(IntraBlockEntry {
                target_op,
                depth: self.depth,
            });
        }

        let mut terminated = false;
        let mut op_idx = 0usize;
        while op_idx < ops.len() {
            while self
                .intra_blocks
                .last()
                .is_some_and(|b| b.target_op == op_idx)
            {
                self.intra_blocks.pop();
                self.pop_end();
            }
            let op = ops[op_idx];
            let next_free =
                op_idx + 1 < ops.len() && intra_targets.binary_search(&(op_idx + 1)).is_err();
            // Fuse 4-byte Reg write + immediate zero-extending copy to enclosing 8-byte Reg
            // (eliminates x86_64 32-bit and AArch64 W-reg read-modify-write + remask bloat).
            if next_free
                && let OptOp::Alu {
                    op: PcodeOp::IntZExt | PcodeOp::Copy,
                    dst:
                        OptDest::Reg {
                            offset: off8,
                            size: 8,
                        },
                    lhs:
                        OptOperand::Reg {
                            offset: off4,
                            size: 4,
                        },
                    rhs: None,
                } = ops[op_idx + 1]
                && off8 == off4
                && try_emit_fused_reg4_to_8(self, op, off8, inst, opt, undo_slots)
            {
                op_idx += 2;
                continue;
            }
            // Fuse comparison/BoolNegate -> immediate CBranch consuming dead Unique temp.
            if next_free
                && let OptOp::Alu {
                    op: cmp_op,
                    dst:
                        OptDest::Unique {
                            offset: uo,
                            size: us,
                        },
                    lhs,
                    rhs,
                } = op
                && is_i32_cond_op(cmp_op)
                && let OptOp::CBranch {
                    target,
                    cond:
                        OptOperand::Unique {
                            offset: co,
                            size: cs,
                        },
                } = ops[op_idx + 1]
                && co == uo
                && cs == us
                && is_unique_dead_after(ops, op_idx + 2, uo, us)
                && emit_alu_i32_cond(self, cmp_op, lhs, rhs)
            {
                match target {
                    BranchTarget::ExternalPc(pc) => {
                        self.push_if(BlockType::Empty);
                        self.emit_branch_or_exit(EmitTarget {
                            from_idx: block_idx,
                            target_pc: pc,
                            next_ctx_w0: inst.next_ctx_w0,
                            retired: retired_after,
                        });
                        self.pop_end();
                    }
                    BranchTarget::IntraOp(t) => {
                        if let Some(rel) = self.intra_rel_depth(t) {
                            self.insn(&I::BrIf(rel));
                        } else {
                            self.insn(&I::Drop);
                        }
                    }
                }
                op_idx += 2;
                continue;
            }
            if self.emit_op(op, block_idx, inst, opt, undo_slots) {
                if self.intra_blocks.is_empty() {
                    terminated = true;
                    break;
                }
                if op_idx + 1 == ops.len() && !has_end_target {
                    terminated = true;
                }
            }
            op_idx += 1;
        }
        while self.intra_blocks.pop().is_some() {
            self.pop_end();
        }
        if terminated {
            self.cur_inst_has_store = false;
            return true;
        }
        if track_smc {
            self.insn(&I::LocalGet(LOC_SMC));
            self.push_if(BlockType::Empty);
            let smc = JitExitReason::Smc;
            self.emit_return_exit(inst.fallthrough_pc, inst.next_ctx_w0, smc, retired_after);
            self.pop_end();
        }
        self.cur_inst_has_store = false;
        false
    }

    fn emit_op(
        &mut self,
        opt_op: OptOp,
        block_idx: usize,
        inst: &OptInst,
        opt: &OptBlock,
        undo_slots: &[UndoSlot],
    ) -> bool {
        use BranchTarget::ExternalPc as Ext;
        let retired_before = u64::from(inst.insn_index);
        let retired = retired_before + 1;
        let entry_w0 = opt.entry_ctx.words[0];
        let mk_slow = |size| MemSlowCtx {
            inst_pc: inst.pc,
            entry_ctx_w0: entry_w0,
            retired_before,
            size,
            undo_slots,
        };
        let mk_tgt = |target_pc| EmitTarget {
            from_idx: block_idx,
            target_pc,
            next_ctx_w0: inst.next_ctx_w0,
            retired,
        };
        match opt_op {
            OptOp::Alu { op, dst, lhs, rhs } => {
                emit_alu(
                    self,
                    AluArgs {
                        opcode: op,
                        dst_size: dst.size(),
                        lhs,
                        rhs,
                    },
                );
                self.emit_store_dest(dst);
                false
            }
            OptOp::Float { op, dst, lhs, rhs } => {
                let strict_fp = self.strict_fp;
                emit_float_op(
                    self,
                    FloatEmitArgs {
                        op,
                        dst,
                        lhs,
                        rhs,
                        strict_fp,
                        bail_ctx: mk_slow(dst.size()),
                    },
                );
                false
            }
            OptOp::FloatExt {
                kind,
                dst,
                a,
                b: Some(b),
                ..
            } if is_float_ext_supported(kind) => {
                let strict_fp = self.strict_fp;
                emit_float_ext_op(
                    self,
                    FloatExtEmitArgs {
                        kind,
                        dst,
                        a,
                        b,
                        strict_fp,
                        bail_ctx: mk_slow(dst.size()),
                    },
                );
                false
            }
            OptOp::FloatExt { .. }
            | OptOp::VecFloat { .. }
            | OptOp::CallOtherInline { .. }
            | OptOp::CsrAccess { .. }
            | OptOp::FastSysreg { .. }
            | OptOp::RvvOp { .. }
            | OptOp::AvxGather { .. }
            | OptOp::VecInt { .. }
            | OptOp::VecMem { .. } => {
                self.emit_restore_undo(undo_slots);
                self.emit_bailout_return(inst.pc, entry_w0, retired_before);
                true
            }
            OptOp::BailIfNonZero { cond } => {
                self.emit_load_operand(cond);
                self.insns(&[I::I64Const(0), I::I64Ne]);
                self.push_if(BlockType::Empty);
                self.emit_restore_undo(undo_slots);
                self.emit_bailout_return(inst.pc, entry_w0, retired_before);
                self.pop_end();
                false
            }
            OptOp::SubPiece {
                dst,
                src,
                byte_offset,
            } => {
                let shift = u64::from(byte_offset) * 8;
                if shift >= 64 {
                    self.insn(&I::I64Const(0));
                } else {
                    self.emit_load_operand(src);
                    if shift > 0 {
                        self.insns(&[I::I64Const(shift as i64), I::I64ShrU]);
                    }
                    self.emit_mask(dst.size());
                }
                self.emit_store_dest(dst);
                false
            }
            OptOp::LoadRam { dst, addr } => {
                emit_load_ram_op(self, dst, addr, opt.addr_mask, mk_slow(dst.size()));
                false
            }
            OptOp::LoadRamPair {
                dst_lo,
                dst_hi,
                addr,
            } => {
                emit_load_ram_pair_op(self, dst_lo, dst_hi, addr, opt.addr_mask, mk_slow(16));
                false
            }
            OptOp::StoreRam { addr, val } => {
                emit_store_ram_op(self, addr, val, opt.addr_mask, mk_slow(val.size()));
                false
            }
            OptOp::StoreRamPair { addr, lo, hi } => {
                emit_store_ram_pair_op(self, addr, lo, hi, opt.addr_mask, mk_slow(16));
                false
            }
            OptOp::StoreRamSpan {
                addr,
                src_unique,
                byte_len,
            } => {
                emit_store_ram_span_op(
                    self,
                    addr,
                    src_unique,
                    byte_len,
                    opt.addr_mask,
                    mk_slow(byte_len),
                );
                false
            }
            OptOp::DivRem { op, dst, lhs, rhs } => {
                let args = AluArgs {
                    opcode: op,
                    dst_size: dst.size(),
                    lhs,
                    rhs: Some(rhs),
                };
                emit_div_rem(self, args, dst, mk_slow(dst.size()));
                false
            }
            OptOp::Branch { target: Ext(pc) } => {
                self.emit_branch_or_exit(mk_tgt(pc));
                true
            }
            OptOp::Branch {
                target: BranchTarget::IntraOp(t),
            } => {
                if let Some(rel) = self.intra_rel_depth(t) {
                    self.insn(&I::Br(rel));
                }
                false
            }
            OptOp::CBranch {
                target: Ext(pc),
                cond,
            } => {
                self.emit_load_operand(cond);
                self.insns(&[I::I64Const(0), I::I64Ne]);
                self.push_if(BlockType::Empty);
                self.emit_branch_or_exit(mk_tgt(pc));
                self.pop_end();
                false
            }
            OptOp::CBranch {
                target: BranchTarget::IntraOp(t),
                cond,
            } => {
                if let Some(rel) = self.intra_rel_depth(t) {
                    self.emit_load_operand(cond);
                    self.insns(&[I::I64Const(0), I::I64Ne, I::BrIf(rel)]);
                }
                false
            }
            OptOp::BranchInd { target } => {
                self.emit_branch_ind(block_idx, target, opt.addr_mask, inst.next_ctx_w0, retired);
                true
            }
            OptOp::ArmBranchInd {
                target,
                tmode,
                tmode_bit,
            } => {
                self.emit_arm_branch_ind(ArmBranchIndArgs {
                    from_idx: block_idx,
                    target,
                    tmode,
                    tmode_bit,
                    addr_mask: opt.addr_mask,
                    base_ctx_w0: inst.next_ctx_w0,
                    retired,
                });
                true
            }
            _ => false,
        }
    }

    fn resolve_internal_target(&self, target: &EmitTarget) -> Option<usize> {
        let _loop_level = self.loop_level?;
        let &dest_idx = self.pc_to_idx.get(&target.target_pc)?;
        if self.entries[dest_idx].ctx_w0 != target.next_ctx_w0 {
            return None;
        }
        if dest_idx <= target.from_idx && !self.enable_self_loop {
            return None;
        }
        Some(dest_idx)
    }

    fn emit_branch_or_exit(&mut self, target: EmitTarget) {
        if let Some(dest_idx) = self.resolve_internal_target(&target) {
            if dest_idx <= target.from_idx {
                self.has_self_loop = true;
            }
            self.emit_internal_jump(dest_idx, target.retired);
        } else {
            self.exit_targets.push(target.target_pc);
            if self.cur_inst_has_store {
                self.insn(&I::LocalGet(LOC_SMC));
                self.push_if(BlockType::Empty);
                let smc = JitExitReason::Smc;
                self.emit_return_exit(target.target_pc, target.next_ctx_w0, smc, target.retired);
                self.pop_end();
            }
            let next = JitExitReason::NextBlock;
            self.emit_return_exit(target.target_pc, target.next_ctx_w0, next, target.retired);
        }
    }

    fn emit_internal_jump(&mut self, dest_idx: usize, retired: u64) {
        let dest_pc = self.entries[dest_idx].entry_pc;
        let dest_w0 = self.entries[dest_idx].ctx_w0;
        let dest_needed = self.entries[dest_idx].insn_count as i64;
        // Check SMC only when the branching instruction itself stored (prior storing instructions
        // already exited on `LOC_SMC != 0` at their own boundary).
        if self.cur_inst_has_store {
            self.insn(&I::LocalGet(LOC_SMC));
            self.push_if(BlockType::Empty);
            self.emit_return_exit(dest_pc, dest_w0, JitExitReason::Smc, retired);
            self.pop_end();
        }
        // Inline small pure latch blocks directly into the inner `loop` header (eliminating
        // outer `br_table` dispatch on 2-block cycles such as `fib`).
        if !self.inlining_latch
            && let Some((latch_idx, latch_blk)) = self.self_latch
            && latch_idx == dest_idx
        {
            self.emit_update_counts(retired);
            self.insns(&[I::LocalGet(LOC_BUDGET), I::I64Const(dest_needed), I::I64LtU]);
            self.push_if(BlockType::Empty);
            self.emit_return_exit(dest_pc, dest_w0, JitExitReason::BudgetExhausted, 0);
            self.pop_end();
            let saved_store = self.cur_inst_has_store;
            let saved_uniques = core::mem::take(&mut self.inst_uniques);
            let saved_intra = core::mem::take(&mut self.intra_blocks);
            self.inlining_latch = true;
            self.has_self_loop = true;
            self.emit_block_body(latch_idx, latch_blk);
            self.inlining_latch = false;
            self.cur_inst_has_store = saved_store;
            self.inst_uniques = saved_uniques;
            self.intra_blocks = saved_intra;
            return;
        }

        let ret_i = retired as i64;
        self.insns(&[
            I::LocalGet(LOC_EXEC),
            I::I64Const(ret_i),
            I::I64Add,
            I::LocalSet(LOC_EXEC),
        ]);
        self.insns(&[I::LocalGet(LOC_BUDGET), I::I64Const(ret_i), I::I64Sub]);
        self.insn(&I::LocalTee(LOC_BUDGET));
        let target_level = if let Some((s_idx, s_lvl)) = self.self_loop
            && s_idx == dest_idx
        {
            self.has_self_loop = true;
            s_lvl
        } else {
            if self.multi_block {
                self.insns(&[I::I32Const(dest_idx as i32), I::LocalSet(LOC_DISPATCH)]);
            }
            self.loop_level.unwrap_or(0)
        };
        let rel_depth = self.depth.saturating_sub(target_level);
        self.insns(&[I::I64Const(dest_needed), I::I64GeU, I::BrIf(rel_depth)]);
        // Commit updated LOC_EXEC/LOC_BUDGET (retired=0 because already updated above).
        self.emit_return_exit(dest_pc, dest_w0, JitExitReason::BudgetExhausted, 0);
    }

    fn emit_inline_return_checks(
        &mut self,
        from_idx: usize,
        fixed_ctx_w0: Option<u32>,
        retired: u64,
    ) {
        if self.loop_level.is_none() || self.return_indices.is_empty() {
            return;
        }
        for i in 0..self.return_indices.len() {
            let ret_idx = self.return_indices[i];
            if ret_idx <= from_idx && !self.enable_self_loop {
                continue;
            }
            let ret_pc = self.entries[ret_idx].entry_pc;
            let ret_w0 = self.entries[ret_idx].ctx_w0;
            if let Some(w0) = fixed_ctx_w0 {
                if w0 != ret_w0 {
                    continue;
                }
                self.insns(&[I::LocalGet(LOC_TMP_A), I::I64Const(ret_pc as i64), I::I64Eq]);
            } else {
                self.insns(&[
                    I::LocalGet(LOC_TMP_A),
                    I::I64Const(ret_pc as i64),
                    I::I64Eq,
                    I::LocalGet(LOC_STATUS),
                    I::I32Const(ret_w0 as i32),
                    I::I32Eq,
                    I::I32And,
                ]);
            }
            self.push_if(BlockType::Empty);
            if ret_idx <= from_idx {
                self.has_self_loop = true;
            }
            self.emit_internal_jump(ret_idx, retired);
            self.pop_end();
        }
    }

    fn emit_branch_ind(
        &mut self,
        from_idx: usize,
        target: OptOperand,
        addr_mask: u64,
        ctx_w0: u32,
        retired: u64,
    ) {
        self.emit_load_operand(target);
        let already_masked = (width_mask(target.size()) & !addr_mask) == 0;
        if addr_mask != u64::MAX && !already_masked {
            self.insns(&[I::I64Const(addr_mask as i64), I::I64And]);
        }
        self.insn(&I::LocalSet(LOC_TMP_A));
        self.emit_inline_return_checks(from_idx, Some(ctx_w0), retired);
        self.emit_update_counts(retired);
        self.insns(&[
            I::LocalGet(LOC_TMP_A),
            I::LocalSet(LOC_ADDR),
            I::I32Const(ctx_w0 as i32),
            I::LocalSet(LOC_DISPATCH),
        ]);
        self.emit_select_smc_or_next_exit();
    }

    fn intra_rel_depth(&self, target_op: usize) -> Option<u32> {
        self.intra_blocks
            .iter()
            .rev()
            .find(|b| b.target_op == target_op)
            .map(|b| self.depth.saturating_sub(b.depth))
    }

    fn emit_arm_branch_ind(&mut self, args: ArmBranchIndArgs) {
        self.emit_load_operand(args.target);
        let mask = args.addr_mask & !1u64;
        self.insns(&[I::I64Const(mask as i64), I::I64And, I::LocalSet(LOC_TMP_A)]);
        let set_w0 = (args.base_ctx_w0 | args.tmode_bit) as i32;
        let clr_w0 = (args.base_ctx_w0 & !args.tmode_bit) as i32;
        self.emit_load_operand(args.tmode);
        self.insns(&[I::I64Const(0), I::I64Ne]);
        self.push_if(BlockType::Result(ValType::I32));
        self.insn(&I::I32Const(set_w0));
        self.insn(&I::Else);
        self.insn(&I::I32Const(clr_w0));
        self.pop_end();
        self.insn(&I::LocalSet(LOC_STATUS));
        self.emit_inline_return_checks(args.from_idx, None, args.retired);
        self.emit_update_counts(args.retired);
        self.insns(&[
            I::LocalGet(LOC_TMP_A),
            I::LocalSet(LOC_ADDR),
            I::LocalGet(LOC_STATUS),
            I::LocalSet(LOC_DISPATCH),
        ]);
        self.emit_select_smc_or_next_exit();
    }

    fn emit_select_smc_or_next_exit(&mut self) {
        if self.cur_inst_has_store {
            self.insns(&[
                I::I32Const(JitExitReason::Smc as i32),
                I::I32Const(JitExitReason::NextBlock as i32),
                I::LocalGet(LOC_SMC),
                I::Select,
                I::LocalSet(LOC_STATUS),
            ]);
        } else {
            self.insns(&[
                I::I32Const(JitExitReason::NextBlock as i32),
                I::LocalSet(LOC_STATUS),
            ]);
        }
        let rel = self.depth.saturating_sub(self.exit_level.unwrap_or(0));
        self.insn(&I::Br(rel));
    }

    pub(super) fn emit_load_operand(&mut self, op: OptOperand) {
        super::alu::emit_load_operand(self, op);
    }

    pub(super) fn emit_mem_load_u(&mut self, offset: u64, size: u8) {
        let a = mau(offset);
        let op = match size {
            1 => I::I64Load8U(a),
            2 => I::I64Load16U(a),
            4 => I::I64Load32U(a),
            _ => I::I64Load(a),
        };
        self.insn(&op);
    }

    pub(super) fn emit_mem_store(&mut self, offset: u64, size: u8) {
        let a = mau(offset);
        let op = match size {
            1 => I::I64Store8(a),
            2 => I::I64Store16(a),
            4 => I::I64Store32(a),
            _ => I::I64Store(a),
        };
        self.insn(&op);
    }

    pub(super) fn emit_store_dest(&mut self, dst: OptDest) {
        super::alu::emit_store_dest(self, dst);
    }

    pub(super) fn emit_restore_undo(&mut self, undo_slots: &[UndoSlot]) {
        for (u_idx, slot) in undo_slots.iter().enumerate().rev() {
            self.insn(&I::LocalGet(LOC_UNDO_BASE + (u_idx as u32)));
            self.emit_store_dest(OptDest::Reg {
                offset: slot.reg_offset,
                size: slot.size,
            });
        }
    }

    pub(super) fn emit_mask(&mut self, size: u8) {
        if size < 8 {
            self.insns(&[I::I64Const(width_mask(size) as i64), I::I64And]);
        }
    }

    pub(super) fn emit_sext_i64(&mut self, size: u8) {
        match size {
            1 => self.insn(&I::I64Extend8S),
            2 => self.insn(&I::I64Extend16S),
            4 => self.insn(&I::I64Extend32S),
            _ => {}
        }
    }

    fn emit_update_counts(&mut self, retired: u64) {
        if retired > 0 {
            let r = retired as i64;
            self.insns(&[
                I::LocalGet(LOC_EXEC),
                I::I64Const(r),
                I::I64Add,
                I::LocalSet(LOC_EXEC),
                I::LocalGet(LOC_BUDGET),
                I::I64Const(r),
                I::I64Sub,
                I::LocalSet(LOC_BUDGET),
            ]);
        }
    }

    fn emit_shared_epilogue(&mut self) {
        self.emit_flush_pinned();
        self.insns(&[
            I::LocalGet(LOC_CTX_BASE),
            I::LocalGet(LOC_EXEC),
            I::I64Store(mau(ctx_off::INSNS_EXECUTED)),
            I::LocalGet(LOC_CTX_BASE),
            I::LocalGet(LOC_BUDGET),
            I::I64Store(mau(ctx_off::ICOUNT_BUDGET)),
        ]);
        if self.any_bailout_call {
            let f_bail = self.helpers.bailout;
            self.insns(&[I::LocalGet(LOC_SMC), I::I32Const(2), I::I32Eq]);
            self.push_if(BlockType::Empty);
            self.insns(&[
                I::LocalGet(LOC_CTX_BASE),
                I::LocalGet(LOC_ADDR),
                I::Call(f_bail),
                I::Drop,
            ]);
            self.pop_end();
        }
        self.insns(&[
            I::LocalGet(LOC_CTX_BASE),
            I::LocalGet(LOC_ADDR),
            I::I64Store(mau(ctx_off::NEXT_PC)),
            I::LocalGet(LOC_CTX_BASE),
            I::LocalGet(LOC_DISPATCH),
            I::I32Store(mau(ctx_off::NEXT_CTX_W0)),
            I::LocalGet(LOC_CTX_BASE),
            I::LocalGet(LOC_STATUS),
            I::I32Store(mau(ctx_off::EXIT_REASON)),
            I::LocalGet(LOC_STATUS),
            I::Return,
        ]);
    }

    fn emit_return_exit(&mut self, next_pc: u64, ctx_w0: u32, reason: JitExitReason, retired: u64) {
        if let Some(lvl) = self.exit_level {
            self.emit_update_counts(retired);
            self.insns(&[
                I::I64Const(next_pc as i64),
                I::LocalSet(LOC_ADDR),
                I::I32Const(ctx_w0 as i32),
                I::LocalSet(LOC_DISPATCH),
                I::I32Const(reason as i32),
                I::LocalSet(LOC_STATUS),
                I::Br(self.depth.saturating_sub(lvl)),
            ]);
            return;
        }
        let code = reason as i32;
        self.insns(&[
            I::LocalGet(LOC_CTX_BASE),
            I::I64Const(next_pc as i64),
            I::I64Store(mau(ctx_off::NEXT_PC)),
            I::LocalGet(LOC_CTX_BASE),
            I::I32Const(ctx_w0 as i32),
            I::I32Store(mau(ctx_off::NEXT_CTX_W0)),
            I::LocalGet(LOC_CTX_BASE),
            I::I32Const(code),
            I::I32Store(mau(ctx_off::EXIT_REASON)),
            I::I32Const(code),
            I::Return,
        ]);
    }

    pub(super) fn emit_return_exit_status(&mut self, next_pc: u64, next_ctx_w0: u32, retired: u64) {
        let lvl = self.exit_level.unwrap_or(0);
        self.emit_update_counts(retired);
        self.insns(&[
            I::I64Const(next_pc as i64),
            I::LocalSet(LOC_ADDR),
            I::I32Const(next_ctx_w0 as i32),
            I::LocalSet(LOC_DISPATCH),
            I::Br(self.depth.saturating_sub(lvl)),
        ]);
    }

    pub(super) fn emit_bailout_return(&mut self, inst_pc: u64, ctx_w0: u32, retired: u64) {
        self.any_bailout_call = true;
        let lvl = self.exit_level.unwrap_or(0);
        self.emit_update_counts(retired);
        self.insns(&[
            I::I64Const(inst_pc as i64),
            I::LocalSet(LOC_ADDR),
            I::I32Const(ctx_w0 as i32),
            I::LocalSet(LOC_DISPATCH),
            I::I32Const(2),
            I::LocalSet(LOC_SMC),
            I::I32Const(JitExitReason::BailoutToInterp as i32),
            I::LocalSet(LOC_STATUS),
            I::Br(self.depth.saturating_sub(lvl)),
        ]);
    }
}

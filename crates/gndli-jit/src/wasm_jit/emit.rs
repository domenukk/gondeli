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

use super::pin::{WasmPinPlan, assign_inst_uniques};
use super::tlb::{emit_load_ram_tlb, emit_load_tlb_base, emit_store_ram_tlb};
use super::{HelperFuncs, WasmCompileOptions, wasm_ctx_off as ctx_off};

// Parameter & local indices inside `run(regs_base: i32, ctx_base: i32) -> i32`:
const LOC_REGS_BASE: u32 = 0; // param i32
pub(super) const LOC_CTX_BASE: u32 = 1; // param i32
const LOC_UNIQ_BASE: u32 = 2; // i32
const LOC_DISPATCH: u32 = 3; // i32
pub(super) const LOC_TMP_A: u32 = 4; // i64
const LOC_TMP_B: u32 = 5; // i64
const LOC_TMP_C: u32 = 6; // i64
const LOC_STATUS: u32 = 7; // i32
const LOC_SMC: u32 = 8; // i32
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

struct DestSlot {
    base: u32,
    offset: u64,
    size: u8,
}

struct MemSlowCtx<'a> {
    inst_pc: u64,
    entry_ctx_w0: u32,
    retired_before: u64,
    size: u8,
    undo_slots: &'a [UndoSlot],
}

struct EmitTarget {
    from_idx: usize,
    target_pc: u64,
    next_ctx_w0: u32,
    retired: u64,
}

struct AluArgs {
    opcode: PcodeOp,
    dst_size: u8,
    lhs: OptOperand,
    rhs: Option<OptOperand>,
}

/// Mutable Wasm function builder tracking structured control-flow nesting depth.
pub(super) struct EmitState {
    func: Function,
    helpers: HelperFuncs,
    enable_tlb: bool,
    enable_self_loop: bool,
    can_loop: bool,
    multi_block: bool,
    depth: u32,
    loop_level: Option<u32>,
    self_loop: Option<(usize, u32)>,
    has_self_loop: bool,
    cur_inst_has_store: bool,
    pinned_loaded: bool,
    pin: WasmPinPlan,
    inst_uniques: Vec<((u32, u8), u32)>,
    pc_to_idx: BTreeMap<u64, usize>,
    entries: Vec<BlockEntry>,
    exit_targets: Vec<u64>,
}

/// Returns `true` when `kind` can be lowered directly without an instruction-boundary bailout.
pub(super) fn is_inst_supported(kind: &OptInstKind) -> bool {
    let OptInstKind::Ops {
        ops, undo_slots, ..
    } = kind
    else {
        return false;
    };
    undo_slots.len() <= MAX_UNDO_SLOTS
        && !ops.iter().any(|op| {
            matches!(
                op,
                OptOp::LoadSpace { .. }
                    | OptOp::LoadRamPair { .. }
                    | OptOp::StoreSpace { .. }
                    | OptOp::StoreRamPair { .. }
                    | OptOp::StoreRamQuad { .. }
                    | OptOp::StoreRamSpan { .. }
                    | OptOp::ZeroCacheLine { .. }
                    | OptOp::UMulHi { .. }
                    | OptOp::UDiv128 { .. }
                    | OptOp::SDiv128 { .. }
                    | OptOp::BailIfNonZero { .. }
                    | OptOp::Float { .. }
                    | OptOp::ArmBranchInd { .. }
                    | OptOp::Branch {
                        target: BranchTarget::IntraOp(_),
                    }
                    | OptOp::CBranch {
                        target: BranchTarget::IntraOp(_),
                        ..
                    }
            )
        })
}

fn block_has_self_edge(opt: &OptBlock) -> bool {
    let entry_pc = opt.entry_pc;
    let entry_w0 = opt.entry_ctx.words[0];
    for inst in &opt.insts {
        let OptInstKind::Ops { ops, .. } = &inst.kind else {
            return false;
        };
        if !is_inst_supported(&inst.kind) {
            return false;
        }
        for op in ops {
            match *op {
                OptOp::Branch {
                    target: BranchTarget::ExternalPc(pc),
                } => return pc == entry_pc && inst.next_ctx_w0 == entry_w0,
                OptOp::CBranch {
                    target: BranchTarget::ExternalPc(pc),
                    ..
                } if pc == entry_pc && inst.next_ctx_w0 == entry_w0 => return true,
                OptOp::BranchInd { .. } => return false,
                _ => {}
            }
        }
    }
    opt.fallthrough_pc == entry_pc && opt.fallthrough_ctx_w0 == entry_w0
}

/// Emits the complete `run(regs_base: i32, ctx_base: i32) -> i32` Wasm function for `blocks`.
pub(super) fn emit_unit_function(
    blocks: &[&OptBlock],
    helpers: HelperFuncs,
    opts: WasmCompileOptions,
) -> EmittedUnit {
    let multi_block = blocks.len() > 1;
    let single_loop = !multi_block && opts.enable_self_loop && block_has_self_edge(blocks[0]);
    let can_loop = multi_block || single_loop;
    let pin = WasmPinPlan::build(blocks, LOC_EXTRA_BASE, can_loop);
    let locals = [
        (2, ValType::I32),
        (3, ValType::I64),
        (2, ValType::I32),
        (2, ValType::I64),
        (2, ValType::I32),
        (2, ValType::I64),
        (
            (MAX_UNDO_SLOTS as u32) + pin.extra_i64_locals(),
            ValType::I64,
        ),
    ];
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
    let mut state = EmitState {
        func: Function::new(locals),
        helpers,
        enable_tlb: opts.enable_tlb,
        enable_self_loop: opts.enable_self_loop,
        can_loop,
        multi_block,
        depth: 0,
        loop_level: None,
        self_loop: None,
        has_self_loop: false,
        cur_inst_has_store: false,
        pinned_loaded: false,
        pin,
        inst_uniques: Vec::new(),
        pc_to_idx,
        entries,
        exit_targets: Vec::new(),
    };
    state.emit_prologue(blocks[0]);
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

impl EmitState {
    #[inline]
    pub(super) fn insn(&mut self, inst: &I<'_>) {
        self.func.instruction(inst);
    }

    #[inline]
    fn insns(&mut self, list: &[I<'_>]) {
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
    fn push_if(&mut self, ty: BlockType) {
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

    fn emit_multi_block_dispatch(&mut self, blocks: &[&OptBlock]) {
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
            let wrap_self = self.enable_self_loop && block_has_self_edge(blk);
            if wrap_self {
                self.push_loop(BlockType::Empty);
                self.self_loop = Some((idx, self.depth));
            }
            self.emit_block_body(idx, blk);
            if wrap_self {
                self.self_loop = None;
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
        let track_smc = *has_store || ops.iter().any(|op| matches!(op, OptOp::StoreRam { .. }));
        self.cur_inst_has_store = track_smc;
        self.inst_uniques = assign_inst_uniques(
            ops,
            self.pin.uniq_base_local,
            self.pin.uniq_local_count as usize,
        );
        if track_smc {
            self.insns(&[I::I32Const(0), I::LocalSet(LOC_SMC)]);
        }
        for op in ops {
            if self.emit_op(*op, block_idx, inst, opt, undo_slots) {
                self.cur_inst_has_store = false;
                return true;
            }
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
                self.emit_alu(AluArgs {
                    opcode: op,
                    dst_size: dst.size(),
                    lhs,
                    rhs,
                });
                self.emit_store_dest(dst);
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
                let size = dst.size();
                self.emit_load_addr(addr, opt.addr_mask);
                if self.enable_tlb && matches!(size, 1 | 2 | 4 | 8) {
                    emit_load_ram_tlb(self, size, |s| s.emit_load_ram_slow(mk_slow(size)));
                } else {
                    self.emit_load_ram_slow(mk_slow(size));
                }
                self.insn(&I::LocalGet(LOC_TMP_A));
                self.emit_mask(size);
                self.emit_store_dest(dst);
                false
            }
            OptOp::StoreRam { addr, val } => {
                let size = val.size();
                self.emit_load_addr(addr, opt.addr_mask);
                self.emit_load_operand(val);
                self.insn(&I::LocalSet(LOC_VAL));
                if self.enable_tlb && matches!(size, 1 | 2 | 4 | 8) {
                    emit_store_ram_tlb(self, size, |s| s.emit_store_ram_slow(mk_slow(size)));
                } else {
                    self.emit_store_ram_slow(mk_slow(size));
                }
                false
            }
            OptOp::DivRem { op, dst, lhs, rhs } => {
                let args = AluArgs {
                    opcode: op,
                    dst_size: dst.size(),
                    lhs,
                    rhs: Some(rhs),
                };
                self.emit_div_rem(args, dst, mk_slow(dst.size()));
                false
            }
            OptOp::Branch { target: Ext(pc) } => {
                self.emit_branch_or_exit(mk_tgt(pc));
                true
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
            OptOp::BranchInd { target } => {
                self.emit_branch_ind(target, opt.addr_mask, inst.next_ctx_w0, retired);
                true
            }
            _ => false,
        }
    }

    fn emit_load_addr(&mut self, addr: OptOperand, addr_mask: u64) {
        self.emit_load_operand(addr);
        if self.enable_tlb && addr_mask != u64::MAX {
            self.insns(&[I::I64Const(addr_mask as i64), I::I64And]);
        }
        self.insn(&I::LocalSet(LOC_ADDR));
    }

    fn emit_load_ram_slow(&mut self, ctx: MemSlowCtx<'_>) {
        let f_load = self.helpers.mem_load;
        let sz = i32::from(ctx.size);
        self.insns(&[
            I::LocalGet(LOC_CTX_BASE),
            I::LocalGet(LOC_ADDR),
            I::I32Const(sz),
        ]);
        self.insns(&[
            I::Call(f_load),
            I::LocalSet(LOC_TMP_A),
            I::LocalGet(LOC_CTX_BASE),
        ]);
        self.insns(&[
            I::I32Load(mau(ctx_off::EXIT_REASON)),
            I::LocalTee(LOC_STATUS),
        ]);
        self.push_if(BlockType::Empty);
        self.emit_restore_undo(ctx.undo_slots);
        self.emit_return_exit_status(ctx.inst_pc, ctx.entry_ctx_w0, ctx.retired_before);
        self.pop_end();
    }

    fn emit_store_ram_slow(&mut self, ctx: MemSlowCtx<'_>) {
        let f_store = self.helpers.mem_store;
        self.insns(&[
            I::LocalGet(LOC_CTX_BASE),
            I::LocalGet(LOC_ADDR),
            I::LocalGet(LOC_VAL),
        ]);
        self.insns(&[I::I32Const(i32::from(ctx.size)), I::Call(f_store)]);
        self.insns(&[I::LocalTee(LOC_STATUS), I::I32Const(1), I::I32Eq]);
        self.push_if(BlockType::Empty);
        self.insns(&[I::I32Const(1), I::LocalSet(LOC_SMC)]);
        self.pop_end();

        self.insns(&[I::LocalGet(LOC_STATUS), I::I32Const(2), I::I32GeU]);
        self.push_if(BlockType::Empty);
        self.emit_restore_undo(ctx.undo_slots);
        self.insns(&[
            I::LocalGet(LOC_CTX_BASE),
            I::I32Load(mau(ctx_off::EXIT_REASON)),
        ]);
        self.insn(&I::LocalSet(LOC_STATUS));
        self.emit_return_exit_status(ctx.inst_pc, ctx.entry_ctx_w0, ctx.retired_before);
        self.pop_end();
    }

    fn emit_div_rem(&mut self, args: AluArgs, dst: OptDest, ctx: MemSlowCtx<'_>) {
        let Some(rhs) = args.rhs else { return };
        self.emit_load_operand(args.lhs);
        self.insn(&I::LocalSet(LOC_TMP_A));
        self.emit_load_operand(rhs);
        self.insns(&[I::LocalTee(LOC_TMP_B), I::I64Eqz]);
        self.push_if(BlockType::Empty);
        self.emit_restore_undo(ctx.undo_slots);
        self.emit_bailout_return(ctx.inst_pc, ctx.entry_ctx_w0, ctx.retired_before);
        self.pop_end();

        if matches!(args.opcode, PcodeOp::IntSDiv | PcodeOp::IntSRem) {
            let sign = (1u64 << (u32::from(args.lhs.size()) * 8 - 1)) as i64;
            let ones = width_mask(rhs.size()) as i64;
            self.insns(&[I::LocalGet(LOC_TMP_A), I::I64Const(sign), I::I64Eq]);
            self.insns(&[
                I::LocalGet(LOC_TMP_B),
                I::I64Const(ones),
                I::I64Eq,
                I::I32And,
            ]);
            self.push_if(BlockType::Empty);
            self.emit_restore_undo(ctx.undo_slots);
            self.emit_bailout_return(ctx.inst_pc, ctx.entry_ctx_w0, ctx.retired_before);
            self.pop_end();
            self.insn(&I::LocalGet(LOC_TMP_A));
            self.emit_sext_i64(args.lhs.size());
            self.insn(&I::LocalGet(LOC_TMP_B));
            self.emit_sext_i64(rhs.size());
            let op = if args.opcode == PcodeOp::IntSDiv {
                I::I64DivS
            } else {
                I::I64RemS
            };
            self.insn(&op);
        } else {
            let op = if args.opcode == PcodeOp::IntDiv {
                I::I64DivU
            } else {
                I::I64RemU
            };
            self.insns(&[I::LocalGet(LOC_TMP_A), I::LocalGet(LOC_TMP_B), op]);
        }
        self.emit_mask(dst.size());
        self.emit_store_dest(dst);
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

    fn emit_branch_ind(&mut self, target: OptOperand, addr_mask: u64, ctx_w0: u32, retired: u64) {
        self.emit_load_operand(target);
        if addr_mask != u64::MAX {
            self.insns(&[I::I64Const(addr_mask as i64), I::I64And]);
        }
        self.insn(&I::LocalSet(LOC_TMP_A));
        self.emit_flush_pinned();
        self.emit_commit_counts(retired);
        self.insns(&[I::LocalGet(LOC_CTX_BASE), I::LocalGet(LOC_TMP_A)]);
        self.insns(&[
            I::I64Store(mau(ctx_off::NEXT_PC)),
            I::LocalGet(LOC_CTX_BASE),
        ]);
        self.insns(&[
            I::I32Const(ctx_w0 as i32),
            I::I32Store(mau(ctx_off::NEXT_CTX_W0)),
        ]);
        if self.cur_inst_has_store {
            self.insn(&I::LocalGet(LOC_SMC));
            self.push_if(BlockType::Empty);
            self.emit_write_exit_and_return(JitExitReason::Smc);
            self.pop_end();
        }
        self.emit_write_exit_and_return(JitExitReason::NextBlock);
    }

    fn emit_alu(&mut self, args: AluArgs) {
        let lsize = args.lhs.size();
        let lbits = i64::from(lsize) * 8;
        match args.opcode {
            PcodeOp::Copy | PcodeOp::IntZExt => {
                self.emit_load_operand(args.lhs);
                if args.dst_size < lsize {
                    self.emit_mask(args.dst_size);
                }
            }
            PcodeOp::IntSExt => {
                self.emit_load_operand(args.lhs);
                self.emit_sext_i64(lsize);
                self.emit_mask(args.dst_size);
            }
            PcodeOp::Int2Comp => {
                self.insn(&I::I64Const(0));
                self.emit_load_operand(args.lhs);
                self.insn(&I::I64Sub);
                self.emit_mask(args.dst_size);
            }
            PcodeOp::IntNegate => {
                self.emit_load_operand(args.lhs);
                self.insns(&[I::I64Const(-1), I::I64Xor]);
                self.emit_mask(args.dst_size);
            }
            PcodeOp::BoolNegate => {
                self.emit_load_operand(args.lhs);
                self.insns(&[I::I64Eqz, I::I64ExtendI32U]);
            }
            PcodeOp::PopCount => {
                self.emit_load_operand(args.lhs);
                self.insn(&I::I64Popcnt);
                self.emit_mask(args.dst_size);
            }
            PcodeOp::LzCount => {
                self.emit_load_operand(args.lhs);
                self.insn(&I::I64Clz);
                if 64 - lbits > 0 {
                    self.insns(&[I::I64Const(64 - lbits), I::I64Sub]);
                }
                self.emit_mask(args.dst_size);
            }
            _ => match args.rhs {
                Some(rhs) => self.emit_binary_alu(args.opcode, args.dst_size, args.lhs, rhs),
                None => self.insn(&I::I64Const(0)),
            },
        }
    }

    fn emit_binary_alu(&mut self, opcode: PcodeOp, dst_size: u8, lhs: OptOperand, rhs: OptOperand) {
        let lsize = lhs.size();
        let lbits = i64::from(lsize) * 8;
        match opcode {
            PcodeOp::IntAdd
            | PcodeOp::IntSub
            | PcodeOp::IntAnd
            | PcodeOp::IntOr
            | PcodeOp::IntXor
            | PcodeOp::IntMult => {
                self.emit_load_operand(lhs);
                self.emit_load_operand(rhs);
                let op = match opcode {
                    PcodeOp::IntAdd => I::I64Add,
                    PcodeOp::IntSub => I::I64Sub,
                    PcodeOp::IntAnd => I::I64And,
                    PcodeOp::IntOr => I::I64Or,
                    PcodeOp::IntXor => I::I64Xor,
                    _ => I::I64Mul,
                };
                self.insn(&op);
                self.emit_mask(dst_size);
            }
            PcodeOp::IntEqual | PcodeOp::IntNotEqual | PcodeOp::IntLess | PcodeOp::IntLessEqual => {
                self.emit_load_operand(lhs);
                self.emit_load_operand(rhs);
                let cmp = match opcode {
                    PcodeOp::IntEqual => I::I64Eq,
                    PcodeOp::IntNotEqual => I::I64Ne,
                    PcodeOp::IntLess => I::I64LtU,
                    _ => I::I64LeU,
                };
                self.insns(&[cmp, I::I64ExtendI32U]);
            }
            PcodeOp::IntSLess | PcodeOp::IntSLessEqual => {
                self.emit_load_operand(lhs);
                self.emit_sext_i64(lsize);
                self.emit_load_operand(rhs);
                self.emit_sext_i64(rhs.size());
                let cmp = if opcode == PcodeOp::IntSLess {
                    I::I64LtS
                } else {
                    I::I64LeS
                };
                self.insns(&[cmp, I::I64ExtendI32U]);
            }
            PcodeOp::IntCarry => {
                self.emit_load_operand(lhs);
                self.insn(&I::LocalTee(LOC_TMP_A));
                self.emit_load_operand(rhs);
                self.insn(&I::I64Add);
                self.emit_mask(lsize);
                self.insns(&[I::LocalGet(LOC_TMP_A), I::I64LtU, I::I64ExtendI32U]);
            }
            PcodeOp::IntSCarry | PcodeOp::IntSBorrow => {
                let sign = (1u64 << (lbits - 1)) as i64;
                let is_c = opcode == PcodeOp::IntSCarry;
                let add_sub = if is_c { I::I64Add } else { I::I64Sub };
                let p1 = if is_c { LOC_TMP_C } else { LOC_TMP_B };
                let p2 = if is_c { LOC_TMP_B } else { LOC_TMP_A };
                self.emit_load_operand(lhs);
                self.insn(&I::LocalSet(LOC_TMP_A));
                self.emit_load_operand(rhs);
                self.insns(&[
                    I::LocalSet(LOC_TMP_B),
                    I::LocalGet(LOC_TMP_A),
                    I::LocalGet(LOC_TMP_B),
                ]);
                self.insns(&[add_sub, I::LocalSet(LOC_TMP_C), I::LocalGet(LOC_TMP_A)]);
                self.insns(&[I::LocalGet(p1), I::I64Xor, I::LocalGet(p2)]);
                self.insns(&[I::LocalGet(LOC_TMP_C), I::I64Xor, I::I64And]);
                self.insns(&[I::I64Const(sign), I::I64And, I::I64Const(0), I::I64Ne]);
                self.insn(&I::I64ExtendI32U);
            }
            PcodeOp::IntLeft | PcodeOp::IntRight | PcodeOp::IntSRight => {
                if let OptOperand::Const { value, size } = rhs {
                    let k = value & width_mask(size);
                    if k == 0 {
                        self.emit_load_operand(lhs);
                        if dst_size < lsize {
                            self.emit_mask(dst_size);
                        }
                    } else if k >= lbits as u64 {
                        if opcode == PcodeOp::IntSRight {
                            self.emit_load_operand(lhs);
                            self.emit_sext_i64(lsize);
                            self.insns(&[I::I64Const(63), I::I64ShrS]);
                            self.emit_mask(dst_size);
                        } else {
                            self.insn(&I::I64Const(0));
                        }
                    } else {
                        self.emit_load_operand(lhs);
                        match opcode {
                            PcodeOp::IntLeft => {
                                self.insns(&[I::I64Const(k as i64), I::I64Shl]);
                                self.emit_mask(dst_size);
                            }
                            PcodeOp::IntRight => {
                                self.insns(&[I::I64Const(k as i64), I::I64ShrU]);
                                if dst_size < lsize {
                                    self.emit_mask(dst_size);
                                }
                            }
                            _ => {
                                self.emit_sext_i64(lsize);
                                self.insns(&[I::I64Const(k as i64), I::I64ShrS]);
                                self.emit_mask(dst_size);
                            }
                        }
                    }
                    return;
                }
                self.emit_load_operand(lhs);
                self.insn(&I::LocalSet(LOC_TMP_A));
                self.emit_load_operand(rhs);
                self.insns(&[I::LocalTee(LOC_TMP_B), I::I64Const(lbits), I::I64GeU]);
                self.push_if(BlockType::Result(ValType::I64));
                if opcode == PcodeOp::IntSRight {
                    self.insn(&I::LocalGet(LOC_TMP_A));
                    self.emit_sext_i64(lsize);
                    self.insns(&[I::I64Const(63), I::I64ShrS]);
                    self.emit_mask(dst_size);
                } else {
                    self.insn(&I::I64Const(0));
                }
                self.insn(&I::Else);
                self.insn(&I::LocalGet(LOC_TMP_A));
                if opcode == PcodeOp::IntSRight {
                    self.emit_sext_i64(lsize);
                }
                let sop = match opcode {
                    PcodeOp::IntLeft => I::I64Shl,
                    PcodeOp::IntRight => I::I64ShrU,
                    _ => I::I64ShrS,
                };
                self.insns(&[I::LocalGet(LOC_TMP_B), sop]);
                self.emit_mask(dst_size);
                self.pop_end();
            }
            PcodeOp::BoolAnd | PcodeOp::BoolOr | PcodeOp::BoolXor => {
                self.emit_load_operand(lhs);
                self.insns(&[I::I64Const(0), I::I64Ne]);
                self.emit_load_operand(rhs);
                let bop = match opcode {
                    PcodeOp::BoolAnd => I::I32And,
                    PcodeOp::BoolOr => I::I32Or,
                    _ => I::I32Xor,
                };
                self.insns(&[I::I64Const(0), I::I64Ne, bop, I::I64ExtendI32U]);
            }
            PcodeOp::Piece => {
                let shift = i64::from(rhs.size()) * 8;
                if shift >= 64 {
                    self.emit_load_operand(rhs);
                } else {
                    self.emit_load_operand(lhs);
                    self.insns(&[I::I64Const(shift), I::I64Shl]);
                    self.emit_load_operand(rhs);
                    self.insn(&I::I64Or);
                }
                self.emit_mask(dst_size);
            }
            _ => self.insn(&I::I64Const(0)),
        }
    }

    fn emit_load_operand(&mut self, op: OptOperand) {
        match op {
            OptOperand::Const { value, size } => {
                self.insn(&I::I64Const((value & width_mask(size)) as i64));
            }
            OptOperand::Reg { offset, size } => {
                if let Some(hit) = self.pin.lookup_reg(offset, size) {
                    self.insn(&I::LocalGet(hit.local));
                    if hit.lane_offset > 0 {
                        self.insns(&[I::I64Const(i64::from(hit.lane_offset) * 8), I::I64ShrU]);
                    }
                    if size < hit.slot_size {
                        self.emit_mask(size);
                    }
                } else {
                    self.insn(&I::LocalGet(LOC_REGS_BASE));
                    self.emit_mem_load_u(u64::from(offset), size);
                }
            }
            OptOperand::Unique { offset, size } => {
                if let Some(&(_, loc)) = self
                    .inst_uniques
                    .iter()
                    .find(|&&(k, _)| k == (offset, size))
                {
                    self.insn(&I::LocalGet(loc));
                } else {
                    self.insn(&I::LocalGet(LOC_UNIQ_BASE));
                    self.emit_mem_load_u(u64::from(offset), size);
                }
            }
        }
    }

    fn emit_mem_load_u(&mut self, offset: u64, size: u8) {
        let a = mau(offset);
        let op = match size {
            1 => I::I64Load8U(a),
            2 => I::I64Load16U(a),
            4 => I::I64Load32U(a),
            _ => I::I64Load(a),
        };
        self.insn(&op);
    }

    fn emit_mem_store(&mut self, offset: u64, size: u8) {
        let a = mau(offset);
        let op = match size {
            1 => I::I64Store8(a),
            2 => I::I64Store16(a),
            4 => I::I64Store32(a),
            _ => I::I64Store(a),
        };
        self.insn(&op);
    }

    fn emit_store_dest(&mut self, dst: OptDest) {
        match dst {
            OptDest::Reg { offset, size } => {
                if let Some(hit) = self.pin.lookup_reg(offset, size) {
                    if size == hit.slot_size && hit.lane_offset == 0 {
                        self.insn(&I::LocalSet(hit.local));
                    } else {
                        let shift = u32::from(hit.lane_offset) * 8;
                        let keep = width_mask(hit.slot_size) & !(width_mask(size) << shift);
                        self.emit_mask(size);
                        if shift > 0 {
                            self.insns(&[I::I64Const(i64::from(shift)), I::I64Shl]);
                        }
                        self.insns(&[
                            I::LocalGet(hit.local),
                            I::I64Const(keep as i64),
                            I::I64And,
                            I::I64Or,
                            I::LocalSet(hit.local),
                        ]);
                    }
                    return;
                }
            }
            OptDest::Unique { offset, size } => {
                if let Some(&(_, loc)) = self
                    .inst_uniques
                    .iter()
                    .find(|&&(k, _)| k == (offset, size))
                {
                    self.insn(&I::LocalSet(loc));
                    return;
                }
            }
        }
        self.insn(&I::LocalSet(LOC_TMP_A));
        let slot = match dst {
            OptDest::Reg { offset, size } => DestSlot {
                base: LOC_REGS_BASE,
                offset: u64::from(offset),
                size,
            },
            OptDest::Unique { offset, size } => DestSlot {
                base: LOC_UNIQ_BASE,
                offset: u64::from(offset),
                size,
            },
        };
        self.insns(&[I::LocalGet(slot.base), I::LocalGet(LOC_TMP_A)]);
        self.emit_mem_store(slot.offset, slot.size);
    }

    fn emit_restore_undo(&mut self, undo_slots: &[UndoSlot]) {
        for (u_idx, slot) in undo_slots.iter().enumerate().rev() {
            self.insn(&I::LocalGet(LOC_UNDO_BASE + (u_idx as u32)));
            self.emit_store_dest(OptDest::Reg {
                offset: slot.reg_offset,
                size: slot.size,
            });
        }
    }

    fn emit_mask(&mut self, size: u8) {
        if size < 8 {
            self.insns(&[I::I64Const(width_mask(size) as i64), I::I64And]);
        }
    }

    fn emit_sext_i64(&mut self, size: u8) {
        match size {
            1 => self.insn(&I::I64Extend8S),
            2 => self.insn(&I::I64Extend16S),
            4 => self.insn(&I::I64Extend32S),
            _ => {}
        }
    }

    fn emit_commit_counts(&mut self, retired: u64) {
        if retired == 0 && !self.can_loop {
            return;
        }
        self.insns(&[I::LocalGet(LOC_CTX_BASE), I::LocalGet(LOC_EXEC)]);
        if retired > 0 {
            self.insns(&[I::I64Const(retired as i64), I::I64Add]);
        }
        self.insns(&[
            I::I64Store(mau(ctx_off::INSNS_EXECUTED)),
            I::LocalGet(LOC_CTX_BASE),
        ]);
        self.insn(&I::LocalGet(LOC_BUDGET));
        if retired > 0 {
            self.insns(&[I::I64Const(retired as i64), I::I64Sub]);
        }
        self.insn(&I::I64Store(mau(ctx_off::ICOUNT_BUDGET)));
    }

    fn emit_store_next_pc_ctx(&mut self, next_pc: u64, next_ctx_w0: u32) {
        self.insns(&[I::LocalGet(LOC_CTX_BASE), I::I64Const(next_pc as i64)]);
        self.insns(&[
            I::I64Store(mau(ctx_off::NEXT_PC)),
            I::LocalGet(LOC_CTX_BASE),
        ]);
        self.insns(&[
            I::I32Const(next_ctx_w0 as i32),
            I::I32Store(mau(ctx_off::NEXT_CTX_W0)),
        ]);
    }

    fn emit_write_exit_and_return(&mut self, reason: JitExitReason) {
        let code = reason as i32;
        self.insns(&[I::LocalGet(LOC_CTX_BASE), I::I32Const(code)]);
        self.insns(&[
            I::I32Store(mau(ctx_off::EXIT_REASON)),
            I::I32Const(code),
            I::Return,
        ]);
    }

    fn emit_return_exit(&mut self, next_pc: u64, ctx_w0: u32, reason: JitExitReason, retired: u64) {
        self.emit_flush_pinned();
        self.emit_commit_counts(retired);
        self.emit_store_next_pc_ctx(next_pc, ctx_w0);
        self.emit_write_exit_and_return(reason);
    }

    fn emit_return_exit_status(&mut self, next_pc: u64, next_ctx_w0: u32, retired: u64) {
        self.emit_flush_pinned();
        self.emit_commit_counts(retired);
        self.emit_store_next_pc_ctx(next_pc, next_ctx_w0);
        self.insns(&[I::LocalGet(LOC_STATUS), I::Return]);
    }

    fn emit_bailout_return(&mut self, inst_pc: u64, ctx_w0: u32, retired: u64) {
        let f_bail = self.helpers.bailout;
        self.emit_flush_pinned();
        self.emit_commit_counts(retired);
        self.insns(&[
            I::LocalGet(LOC_CTX_BASE),
            I::I64Const(inst_pc as i64),
            I::Call(f_bail),
        ]);
        self.insn(&I::Drop);
        self.emit_store_next_pc_ctx(inst_pc, ctx_w0);
        self.emit_write_exit_and_return(JitExitReason::BailoutToInterp);
    }
}
